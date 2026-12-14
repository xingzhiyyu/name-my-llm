"""Fine-tune the S9250 masked-mean classifier on the fixed official 2159 split."""
import argparse, csv, json, math, os, random, shutil, time
from pathlib import Path
import numpy as np
import torch
from peft import PeftModel, get_peft_model_state_dict
from safetensors.torch import load_file
from transformers import AutoTokenizer, Qwen3ForSequenceClassification, set_seed
from transformers.modeling_outputs import SequenceClassifierOutputWithPast

def encode(texts, tokenizer):
    features = []
    truncated = 0
    for start in range(0, len(texts), 128):
        batch = tokenizer(texts[start:start + 128], add_special_tokens=False,
                          truncation=False, return_attention_mask=False)["input_ids"]
        for ids in batch:
            if not ids:
                ids = [tokenizer.eos_token_id]
            if len(ids) > 1024:
                ids = ids[:768] + ids[-256:]
                truncated += 1
            features.append({"input_ids": ids})
    print(f"Tokenized {len(features)} rows, truncated {truncated}", flush=True)
    return features


class MeanSequenceClassification:
    def forward(
        self, input_ids=None, attention_mask=None, position_ids=None,
        past_key_values=None, inputs_embeds=None, labels=None, use_cache=None, **kwargs,
    ):
        if attention_mask is None or attention_mask.ndim != 2:
            raise ValueError("Mean pooling requires a two-dimensional token attention mask")
        outputs = self.model(
            input_ids=input_ids, attention_mask=attention_mask, position_ids=position_ids,
            past_key_values=past_key_values, inputs_embeds=inputs_embeds,
            use_cache=use_cache, **kwargs,
        )
        mask = attention_mask.unsqueeze(-1).to(dtype=torch.bool)
        hidden = outputs.last_hidden_state
        summed = hidden.masked_fill(~mask, 0).sum(dim=1, dtype=torch.float32)
        count = mask.sum(dim=1).clamp_min(1)
        logits = self.score((summed / count).to(dtype=hidden.dtype))
        loss = None if labels is None else torch.nn.functional.cross_entropy(logits.float(), labels)
        return SequenceClassifierOutputWithPast(
            loss=loss, logits=logits, past_key_values=outputs.past_key_values,
            hidden_states=outputs.hidden_states, attentions=outputs.attentions,
        )


class Qwen3ForMeanSequenceClassification(MeanSequenceClassification, Qwen3ForSequenceClassification):
    pass

def collate(examples, tokenizer):
    features = [{"input_ids": example["input_ids"]} for example in examples]
    result = tokenizer.pad(features, padding=True, pad_to_multiple_of=8, return_tensors="pt")
    if "labels" in examples[0]:
        result["labels"] = torch.tensor([example["labels"] for example in examples], dtype=torch.long)
    return result


def read_data():
    def read(split):
        with open(f'data/{split}_split.csv', encoding='utf-8', newline='') as f:
            return list(csv.DictReader(f))
    train, val = read('train'), read('validation')
    assert len(train)==2159 and len(val)==540 and len({r['id'] for r in train+val})==2699
    assert not {r['prompt_id'] for r in train} & {r['prompt_id'] for r in val}
    labels = sorted({r['model'] for r in train})
    assert len(labels)==18 and set(labels)=={r['model'] for r in val}
    return train,val,labels


def load_adapter(base, path):
    assert json.loads((path/'pooling.json').read_text())['pooling']=='mean'
    model=PeftModel.from_pretrained(base,str(path),is_trainable=True)
    actual=get_peft_model_state_dict(model,save_embedding_layers=False)
    saved=load_file(str(path/'adapter_model.safetensors'))
    assert actual.keys()==saved.keys(), 'Adapter key mismatch'
    for key,t in actual.items():
        if not torch.equal(t.detach().cpu(),saved[key].to(t.dtype)):
            raise ValueError(f'Failed to restore {key}')
    for name,p in model.named_parameters():
        if p.requires_grad:
            assert 'lora_' in name or 'score.' in name, name
            p.data=p.data.float()
    assert any('score.' in k and v.requires_grad for k,v in model.named_parameters())
    model.print_trainable_parameters()
    return model


def run(args, device='cuda'):
    set_seed(42)
    train,val,labels=read_data()
    path=os.environ['MODEL_DIR']
    tokenizer=AutoTokenizer.from_pretrained(path,local_files_only=True,use_fast=True)
    tokenizer.pad_token=tokenizer.eos_token
    tokenizer.padding_side='right'
    def features(rows):
        xs=encode([r['text'] for r in rows],tokenizer)
        for x,r in zip(xs,rows):
            x['labels']=labels.index(r['model'])
        return xs
    tr,va=features(train),features(val)
    dtype=torch.bfloat16 if device=='cuda' else torch.float32
    base=Qwen3ForMeanSequenceClassification.from_pretrained(
        path,local_files_only=True,num_labels=18,id2label=dict(enumerate(labels)),
        label2id={c:i for i,c in enumerate(labels)},pad_token_id=tokenizer.pad_token_id,
        use_cache=False,dtype=dtype,attn_implementation='sdpa')
    # Keep the saved fp32 classification head intact during PEFT injection.
    base.score.float()
    model=load_adapter(base,Path('s9250')).to(device)
    if args.checkpointing:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
    out=Path(args.out)
    out.mkdir(parents=True,exist_ok=False)
    (out/'settings.json').write_text(json.dumps(vars(args),indent=2))
    optimizer=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                                lr=args.lr,weight_decay=.01)
    def batch(ds,indices):
        return collate([ds[i] for i in indices],tokenizer).to(device)
    def forward(b):
        with torch.autocast(device_type=device,dtype=dtype,enabled=device=='cuda'):
            return model(input_ids=b['input_ids'],attention_mask=b['attention_mask']).logits.float()
    best=(-1.,-math.inf)
    @torch.no_grad()
    def evaluate(epoch):
        nonlocal best
        model.eval()
        logits=torch.empty(len(va),18)
        order=sorted(range(len(va)),key=lambda i:len(va[i]['input_ids']))
        for j in range(0,len(order),args.batch):
            ix=order[j:j+args.batch]
            logits[ix]=forward(batch(va,ix)).cpu()
        if not torch.isfinite(logits).all():
            raise ValueError('Non-finite validation logits')
        y=torch.tensor([x['labels'] for x in va])
        loss=torch.nn.functional.cross_entropy(logits,y).item()
        ok=logits.argmax(1)==y
        ba=torch.stack([ok[y==i].float().mean() for i in range(18)]).mean().item()
        score=(ba,-loss)
        info=dict(epoch=epoch,accuracy=ok.float().mean().item(),balanced_accuracy=ba,
                  loss=loss,source_step=9250,train_rows=len(train),validation_rows=len(val))
        print(info,flush=True)
        with (out/'metrics.jsonl').open('a') as f:
            print(json.dumps(info),file=f)
        folder=out/f'epoch_{epoch}'
        folder.mkdir()
        np.savez_compressed(folder/'val_logits.npz',logits=logits.numpy(),
                            ids=[r['id'] for r in val],classes=labels)
        if epoch:
            model.save_pretrained(folder,safe_serialization=True,save_embedding_layers=False)
            cfg=folder/'adapter_config.json'
            obj=json.loads(cfg.read_text())
            obj['base_model_name_or_path']='Qwen/Qwen3-8B'
            cfg.write_text(json.dumps(obj,indent=2))
        else:
            for file in ('adapter_config.json','adapter_model.safetensors'):
                shutil.copy2(Path('s9250')/file,folder/file)
        for name,data in [('pooling',{'pooling':'mean'}),('labels',labels),('validation',info)]:
            (folder/f'{name}.json').write_text(json.dumps(data,indent=2))
        if score>best:
            best=score
            (out/'best.txt').write_text(folder.name+'\n')
        (out/'last.txt').write_text(folder.name+'\n')

    evaluate(0)
    steps=math.ceil(len(tr)/args.effective_batch)
    total=steps*args.epochs
    warm=max(1,round(.05*total))
    for epoch in range(1,args.epochs+1):
        model.train()
        rng=random.Random(42+epoch)
        order=list(range(len(tr)))
        rng.shuffle(order)
        order.sort(key=lambda i:len(tr[i]['input_ids']))
        groups=[order[i:i+args.effective_batch] for i in range(0,len(tr),args.effective_batch)]
        rng.shuffle(groups)
        for j,ix in enumerate(groups):
            step=(epoch-1)*steps+j+1
            lr=args.lr*min(step/warm,1.)*(.55+.45*math.cos(math.pi*max(0,step-warm)/max(1,total-warm)))
            for group in optimizer.param_groups:
                group['lr']=lr
            optimizer.zero_grad(set_to_none=True)
            running=0.
            for offset in range(0,len(ix),args.batch):
                b=batch(tr,ix[offset:offset+args.batch])
                loss=torch.nn.functional.cross_entropy(forward(b),b['labels'],reduction='sum')/len(ix)
                loss.backward()
                running+=loss.detach()
            torch.nn.utils.clip_grad_norm_(model.parameters(),.5,error_if_nonfinite=True)
            optimizer.step()
            if j%10==0 or j+1==steps:
                print(f'epoch={epoch} step={step}/{total} loss={running.item():.4f} lr={lr:.3g}',flush=True)
        evaluate(epoch)
    print('Best:',out/(out/'best.txt').read_text().strip())
    print('Last:',out/(out/'last.txt').read_text().strip())


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--epochs',type=int,default=3)
    p.add_argument('--lr',type=float,default=1e-5)
    p.add_argument('--batch',type=int)
    p.add_argument('--effective-batch',type=int,default=16)
    p.add_argument('--checkpointing',action=argparse.BooleanOptionalAction,default=None)
    p.add_argument('--out',default=time.strftime('runs/%Y%m%d-%H%M%S'))
    args=p.parse_args()
    assert torch.version.hip and torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    gib=torch.cuda.mem_get_info()[0]/2**30
    if args.batch is None:
        args.batch=8 if gib>=70 else 4 if gib>=38 else 1
    if args.checkpointing is None:
        args.checkpointing=gib<70
    assert args.lr>0 and args.epochs>=1 and 0<args.batch<=args.effective_batch
    print(f'Available GPU memory {gib:.1f} GiB', args)
    run(args)
