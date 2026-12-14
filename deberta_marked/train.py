"""Two-stage DeBERTa with aligned style marks. Run data.py first."""
import argparse
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from transformers import set_seed
from data import cached
from model import Classifier


def groups(xs, size, seed):
    rng = random.Random(seed)
    order = list(range(len(xs)))
    rng.shuffle(order)
    # Sort within random windows to reduce padding while varying batch partners.
    batches = []
    for i in range(0, len(order), size*64):
        window = sorted(order[i:i+size*64], key=lambda j:len(xs[j]), reverse=True)
        batches.extend(window[j:j+size] for j in range(0,len(window),size))
    rng.shuffle(batches)
    return batches


def run(args):
    set_seed(42)
    out = Path(args.out)
    out.mkdir(exist_ok=True, parents=True)
    checkpoint = out/'resume.pt'
    if (out/'done.json').exists():
        raise ValueError('Already completed')
    valid, ids, labels = cached('val')
    official, _, lab2 = cached('train')
    ext, _, lab1 = cached('pool')
    assert lab1 == lab2 == labels and len(labels)==18
    assert [len(d[0]) for d in (ext,official,valid)]==[200000,2159,540]
    budget = args.tokens
    model = Classifier(args.base, labels).cuda()
    if args.checkpointing:
        model.net.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
    print('GPU',torch.cuda.get_device_name(),'token budget',budget)
    params = {k:v for k,v in model.named_parameters() if v.requires_grad}
    settings = dict(base='microsoft/deberta-v3-base', labels=labels, max_length=512,
                    tail=128, seed=42, stages=[[1,32,2e-5,1e-4],[3,16,6e-6,3e-5]])
    if args.extra_pool:
        source = Path(args.base)
        origin = json.loads((source/'metrics.json').read_text())
        assert origin['name']=='s1_05000'
        assert json.loads((source/'settings.json').read_text())['labels']==labels
        settings.update(source='s1_05000', seed=43,
                        stages=[[args.extra_pool,32,8e-6,4e-5]])
    saved = None
    best = {}
    if checkpoint.exists():
        saved = torch.load(checkpoint, map_location='cpu', weights_only=True)
        assert saved['settings'] == settings and params.keys() == saved['params'].keys()
        with torch.no_grad():
            for k,v in params.items():
                v.copy_(saved['params'][k])
        best = saved['best']
        print('Resuming', saved['stage'], saved['step'])
    (out/'settings.json').write_text(json.dumps(settings, indent=2))

    def batches(data, indexes):
        xs, ys = data
        width = (max(len(xs[j]) for j in indexes)+7)//8*8
        count = max(1, budget//width)
        for i in range(0,len(indexes),count):
            ix = indexes[i:i+count]
            features = torch.zeros(len(ix),width,3,dtype=torch.int32)
            for row,j in enumerate(ix):
                features[row,:len(xs[j])] = xs[j]
            with torch.autocast('cuda', dtype=torch.bfloat16):
                logits = model(features.cuda()).float()
            yield ix, logits, ys[ix].cuda()

    @torch.no_grad()
    def evaluate(stage, step):
        model.eval()
        logits = torch.empty(len(ids),18)
        order = sorted(range(len(ids)), key=lambda j:len(valid[0][j]))
        for i in range(0,len(order),32):
            for ix,z,_ in batches(valid,order[i:i+32]):
                logits[ix] = z.cpu()
        assert logits.isfinite().all()
        y = valid[1]
        ok = logits.argmax(1) == y
        recall = [ok[y==i].float().mean().item() for i in range(18)]
        score = sum(recall)/18
        loss = F.cross_entropy(logits,y).item()
        if step == 0:
            assert abs(score-origin['balanced_accuracy'])<1e-6 and abs(loss-origin['loss'])<1e-5
            print('Warm start verified',score,loss)
            return
        name = f's{stage}_{step:05d}'
        metrics = dict(name=name, balanced_accuracy=score, accuracy=ok.float().mean().item(),
                       loss=loss, recall=dict(zip(labels,recall)))
        print(json.dumps(metrics))
        with (out/'metrics.jsonl').open('a') as f:
            print(json.dumps(metrics),file=f)
        np.savez_compressed(out/(name+'.npz'), logits=logits.numpy(), ids=ids,
                            classes=labels, y=y.numpy())
        if stage not in best or (score,-loss) > tuple(best[stage][:2]):
            best[stage] = [score,-loss,name]
            dst = out/f'best_s{stage}'
            model.save(dst)
            (dst/'settings.json').write_text(json.dumps(settings,indent=2))
            (dst/'metrics.json').write_text(json.dumps(metrics,indent=2))
        model.train()

    if args.extra_pool and saved is None:
        evaluate(1,0)
    for stage, data in enumerate((ext,) if args.extra_pool else (ext,official),1):
        if saved and saved['stage'] > stage:
            continue
        epochs, size, lr, head_lr = settings['stages'][stage-1]
        steps = math.ceil(len(data[0])/size)
        total = epochs*steps
        warm = max(1,round(.05*total))
        enc = [p for k,p in params.items() if k.startswith('net.deberta.')]
        head = [p for k,p in params.items() if not k.startswith('net.deberta.')]
        opt = torch.optim.AdamW([{'params':enc},{'params':head}],weight_decay=.01,fused=True)
        start = 0
        if saved and saved['stage'] == stage:
            opt.load_state_dict(saved['optimizer'])
            torch.set_rng_state(saved['cpu'])
            torch.cuda.set_rng_state(saved['gpu'])
            start = saved['step']
            saved = None
        model.train()
        t = time.monotonic()
        for epoch in range(epochs):
            for j,ix in enumerate(groups(data[0],size,settings['seed']+epoch),1):
                step = epoch*steps+j
                if step <= start:
                    continue
                factor = min(1.,step/warm)*(.55+.45*math.cos(math.pi*max(0,step-warm)/(total-warm)))
                for group,peak in zip(opt.param_groups,(lr,head_lr)):
                    group['lr'] = peak*factor
                opt.zero_grad(set_to_none=True)
                loss_sum = 0.
                for _, z, y in batches(data,ix):
                    loss = F.cross_entropy(z,y,reduction='sum')/len(ix)
                    loss.backward()
                    loss_sum += loss.detach()
                torch.nn.utils.clip_grad_norm_(list(params.values()),1.,error_if_nonfinite=True)
                opt.step()
                if step <= start+3 or step%20==0 or step==total:
                    print(f'stage={stage} step={step}/{total} loss={loss_sum.item():.4f} '
                          f'sec/step={(time.monotonic()-t)/(step-start):.3f} '
                          f'peakGB={torch.cuda.max_memory_allocated()/1e9:.1f}')
                check = (j in {1563,3125,4688,6250}) if args.extra_pool else (stage==1 and step%1250==0)
                if step%steps==0 or check:
                    evaluate(stage,step)
                if step%250==0 or step%steps==0 or check or (stage==1 and step in (50, 150)):
                    tmp = out/'writing.pt'
                    torch.save(dict(params={k:v.detach() for k,v in params.items()},optimizer=opt.state_dict(),
                                    settings=settings,stage=stage,step=step,best=best,cpu=torch.get_rng_state(),
                                    gpu=torch.cuda.get_rng_state()),tmp)
                    tmp.replace(checkpoint)
                    if stage == 1 and step == 50:
                        first = out/'first50.pt'
                        if not first.exists():
                            first.hardlink_to(checkpoint)
                    (out/'step.txt').write_text(f'{stage} {step}')
        del opt
    (out/'done.json').write_text(json.dumps(best,indent=2))
    print('DONE',best)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--base',default='base')
    p.add_argument('--out',default='marked_run')
    p.add_argument('--tokens',type=int,default=4096)
    p.add_argument('--checkpointing',action='store_true')
    p.add_argument('--extra-pool', type=int, choices=[1,2], default=0)
    run(p.parse_args())
