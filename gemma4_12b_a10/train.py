"""Two-stage Gemma 4 12B NF4 QLoRA training. Usage from the package root: python -u train.py."""
import argparse
import json
import math
import random
import time
import shutil
import fcntl
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, set_seed

from data import encode, load
from model import build_model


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


def run(args, device='cuda'):
    gpu = device == 'cuda'
    set_seed(42)
    out = Path(args.out)
    out.mkdir(exist_ok=True, parents=True)
    checkpoint = out/'resume.pt'
    if (out/'done.json').exists():
        raise ValueError('Already completed')
    if args.benchmark and checkpoint.exists():
        raise ValueError('This run already has a checkpoint. Resume without --benchmark.')
    pool, train, val, labels = load(Path(args.data))
    tok = AutoTokenizer.from_pretrained(args.base, local_files_only=True)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = 'right'
    assert isinstance(tok.pad_token_id, int)
    print('Encoding', len(pool), len(train), len(val))
    ext, official, valid = [encode(rows, tok, labels) for rows in (pool, train, val)]
    del pool, train
    budget = args.tokens
    model = build_model(args.base, args.mode, device=0 if gpu else 'cpu')
    model.encoder.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
    print('Device', torch.cuda.get_device_name() if gpu else 'CPU test',
          'tokens', budget, 'max microbatch', args.microbatch, 'depths', model.head.depths)
    model.encoder.print_trainable_parameters()
    params = {k:v for k,v in model.named_parameters() if v.requires_grad}
    settings = dict(quantization='nf4-double', compute='bf16', checkpointing=True,
                    mode=args.mode, base='google/gemma-4-12B', labels=labels,
                    depths=model.head.depths, max_length=1024, tail=256, seed=42,
                    stages=[[1,32,1e-4,8e-4],[3,16,1e-5,8e-5]])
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
        count = min(args.microbatch, max(1, budget//width))
        for i in range(0,len(indexes),count):
            ix = indexes[i:i+count]
            ids = torch.full((len(ix),width),tok.pad_token_id,dtype=torch.long)
            mask = torch.zeros_like(ids)
            for row,j in enumerate(ix):
                ids[row,:len(xs[j])] = xs[j]
                mask[row,:len(xs[j])] = 1
            with torch.autocast(device, dtype=torch.bfloat16):
                logits = model(ids.to(device), mask.to(device)).float()
            yield ix, logits, ys[ix].to(device)

    @torch.no_grad()
    def evaluate(stage, step):
        model.eval()
        logits = torch.empty(len(val),18)
        order = sorted(range(len(val)), key=lambda j:len(valid[0][j]))
        for i in range(0,len(order),32):
            for ix,z,_ in batches(valid,order[i:i+32]):
                logits[ix] = z.cpu()
        assert logits.isfinite().all()
        y = valid[1]
        ok = logits.argmax(1) == y
        recall = [ok[y==i].float().mean().item() for i in range(18)]
        score = sum(recall)/18
        loss = F.cross_entropy(logits,y).item()
        name = f's{stage}_{step:05d}'
        metrics = dict(name=name, balanced_accuracy=score, accuracy=ok.float().mean().item(),
                       loss=loss, recall=dict(zip(labels,recall)))
        if args.mode == 'depth':
            metrics.update(mix=model.head.mix.softmax(0).tolist(),
                           temperature=(-model.head.log_scale.clamp(0,math.log(100.))).exp().item())
        print(json.dumps(metrics))
        with (out/'metrics.jsonl').open('a') as f:
            print(json.dumps(metrics),file=f)
        np.savez_compressed(out/(name+'.npz'), logits=logits.numpy(), ids=[r['id'] for r in val],
                            classes=labels, y=y.numpy())
        if stage not in best or (score,-loss) > tuple(best[stage][:2]):
            best[stage] = [score,-loss,name]
            dst = out/f'best_s{stage}'
            model.encoder.save_pretrained(dst,save_embedding_layers=False)
            torch.save(model.head.state_dict(),dst/'head.pt')
            (dst/'settings.json').write_text(json.dumps(settings,indent=2))
            (dst/'metrics.json').write_text(json.dumps(metrics,indent=2))
        model.train()

    for stage, data in enumerate((ext,official),1):
        if saved and saved['stage'] > stage:
            continue
        epochs, size, lr, head_lr = settings['stages'][stage-1]
        steps = math.ceil(len(data[0])/size)
        total = epochs*steps
        warm = max(1,round(.05*total))
        opt = torch.optim.AdamW([{'params':[p for p in model.encoder.parameters() if p.requires_grad]},
                                 {'params':list(model.head.parameters())}],weight_decay=.01,fused=gpu)
        start = 0
        if saved and saved['stage'] == stage:
            opt.load_state_dict(saved['optimizer'])
            torch.set_rng_state(saved['cpu'])
            if gpu:
                torch.cuda.set_rng_state(saved['gpu'])
            start = saved['step']
            saved = None
        model.train()
        if args.benchmark and stage == 1:
            # Full-length stress test; no optimizer update, restore randomness.
            with torch.random.fork_rng(devices=[0] if gpu else []):
                ids = torch.full((1,1024), 4, dtype=torch.long, device=device)
                with torch.autocast(device,dtype=torch.bfloat16):
                    probe = model(ids,torch.ones_like(ids)).float()
                F.cross_entropy(probe,torch.zeros(1,dtype=torch.long,device=device)).backward()
                opt.zero_grad(set_to_none=True)
                del ids, probe
                if gpu:
                    torch.cuda.synchronize()
                    print('1024-token backward peak GiB',torch.cuda.max_memory_allocated()/2**30)
        t = time.monotonic()
        for epoch in range(epochs):
            for j,ix in enumerate(groups(data[0],size,42+epoch),1):
                step = epoch*steps+j
                if step <= start:
                    continue
                factor = min(1.,step/warm)*(.55+.45*math.cos(math.pi*max(0,step-warm)/max(1,total-warm)))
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
                if args.benchmark and stage==1 and step in (2,20):
                    if gpu:
                        torch.cuda.synchronize()
                    if step==2:
                        started=time.monotonic()
                    else:
                        seconds=(time.monotonic()-started)/18
                if step%steps==0 or (stage==1 and step%1250==0):
                    evaluate(stage,step)
                if step%250==0 or step%steps==0 or (stage==1 and step in (20, 50, 150)):
                    tmp = out/'writing.pt'
                    torch.save(dict(params={k:v.detach() for k,v in params.items()},optimizer=opt.state_dict(),
                                    settings=settings,stage=stage,step=step,best=best,cpu=torch.get_rng_state(),
                                    gpu=torch.cuda.get_rng_state() if gpu else None),tmp)
                    tmp.replace(checkpoint)
                    if stage == 1 and step == 50:
                        first = out/'first50.pt'
                        if not first.exists():
                            try:
                                first.hardlink_to(checkpoint)
                            except OSError:
                                shutil.copyfile(checkpoint, first)
                    (out/'step.txt').write_text(f'{stage} {step}')
                if step == 20 and stage == 1 and args.benchmark:
                    stats = dict(seconds_per_step=seconds, estimated_stage1_hours=seconds*steps/3600,
                                 peak_gib=torch.cuda.max_memory_allocated()/2**30 if gpu else None,
                                 microbatch=args.microbatch, tokens=args.tokens)
                    print('BENCHMARK',stats)
                    (out/'benchmark.json').write_text(json.dumps(stats,indent=2))
                    print('Step 20 saved. Run without --benchmark to continue.')
                    return
        del opt
    (out/'done.json').write_text(json.dumps(best,indent=2))
    print('DONE',best)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--mode', choices=['depth','mean'], default='depth')
    p.add_argument('--base',default='model')
    p.add_argument('--data',default='data')
    p.add_argument('--out',default='gemma_a10_run')
    p.add_argument('--tokens',type=int,default=1024)
    p.add_argument('--microbatch',type=int,default=4)
    p.add_argument('--benchmark',action='store_true')
    args = p.parse_args()
    if args.tokens < 1 or args.microbatch < 1:
        p.error('tokens and microbatch must be positive')
    Path(args.out).mkdir(parents=True, exist_ok=True)
    with (Path(args.out)/'train.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(args)
