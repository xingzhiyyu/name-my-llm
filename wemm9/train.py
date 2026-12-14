"""Train a text-only WeMM classifier, saving adapters and ID-aligned holdout logits."""
import argparse
import json
import math
from pathlib import Path
import random
import time

import numpy as np
import torch
import torch.nn.functional as F
from model import Classifier, backbone
from prepare import unpack


def groups(xs, size, seed):
    rng = random.Random(seed)
    order = list(range(len(xs)))
    rng.shuffle(order)
    batches = []
    for i in range(0, len(order), size*64):
        window = sorted(order[i:i+size*64], key=lambda j: len(xs[j]), reverse=True)
        batches.extend(window[j:j+size] for j in range(0, len(window), size))
    rng.shuffle(batches)
    return batches


def batches(data, indices, tokens, pad):
    xs, ys = data
    width = (max(len(xs[j]) for j in indices)+7)//8*8
    count = max(1, tokens//width)
    for i in range(0, len(indices), count):
        ix = indices[i:i+count]
        ids = torch.full((len(ix), width), pad, dtype=torch.long)
        mask = torch.zeros_like(ids)
        for row, j in enumerate(ix):
            end = len(xs[j])
            ids[row, :end] = xs[j]
            mask[row, :end] = 1
        yield ix, ids.cuda(), mask.cuda(), ys[ix].cuda()


@torch.inference_mode()
def predict(model, valid, tokens, pad, quant=False, features=False):
    model.eval()
    scores = torch.empty(len(valid[0]), 4096 if features else 18)
    order = sorted(range(len(scores)), key=lambda j: len(valid[0][j]))
    for i in range(0, len(order), 32):
        for ix, ids, mask, _ in batches(valid, order[i:i+32], tokens, pad):
            with torch.autocast('cuda', enabled=not quant, dtype=torch.bfloat16):
                scores[ix] = model(ids, mask, features).cpu()
    if not scores.isfinite().all():
        raise FloatingPointError('nonfinite validation outputs')
    return scores


def metrics(z, y):
    ok = z.argmax(1).eq(y)
    return dict(ba=torch.stack([ok[y == i].float().mean() for i in range(18)]).mean().item(),
                loss=F.cross_entropy(z, y).item(), correct=ok.sum().item())


def save(obj, path):
    tmp = path.with_suffix('.tmp')
    torch.save(obj, tmp)
    tmp.replace(path)


def run(args):
    torch.manual_seed(42)
    out = Path('run')
    out.mkdir(exist_ok=True)
    assert not (out/'done.json').exists(), 'already completed'
    d = torch.load('encoded.pt', map_location='cpu', weights_only=True)
    valid = unpack(d['valid'])
    model = Classifier(backbone('base'))
    if args.checkpointing:
        model.encoder.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
    settings = dict(base='tencent/WeMM-Embedding-9B', labels=d['labels'], rank=16, alpha=32,
                    max_length=1024, tail=256, seed=42,
                    stages=[[1, 32, 1e-4, 8e-4], [3, 16, 1e-5, 8e-5]])
    print('GPU', torch.cuda.get_device_name(), 'tokens', args.tokens, 'trainable',
          sum(p.numel() for p in model.adapter().values()))
    checkpoint = out/'resume.pt'
    best = {}
    saved = None
    if checkpoint.exists():
        saved = torch.load(checkpoint, map_location='cpu', weights_only=True)
        assert saved['settings'] == settings and saved['params'].keys() == model.adapter().keys()
        for k, v in model.adapter().items():
            v.copy_(saved['params'][k])
        best = saved['best']
        print('Resuming', saved['stage'], saved['step'])
    (out/'settings.json').write_text(json.dumps(settings, indent=2))

    def evaluate(stage, step):
        z = predict(model, valid, args.tokens, d['pad'])
        name = f's{stage}_{step:05d}'
        m = dict(name=name, **metrics(z, valid[1]), last_weight=model.head.gate.sigmoid().item())
        print(json.dumps(m))
        with (out/'metrics.jsonl').open('a') as f:
            print(json.dumps(m), file=f)
        np.savez_compressed(out/(name+'.npz'), logits=z.numpy(), ids=d['ids'],
                            classes=d['labels'], y=valid[1].numpy())
        if stage not in best or (m['ba'], -m['loss']) > tuple(best[stage][:2]):
            best[stage] = [m['ba'], -m['loss'], name]
            dst = out/f'best_s{stage}'
            dst.mkdir(exist_ok=True)
            save(model.adapter(), dst/'adapter.pt')
            (dst/'settings.json').write_text(json.dumps(settings, indent=2))
            (dst/'metrics.json').write_text(json.dumps(m, indent=2))
        model.train()

    for stage, key in enumerate(('ext', 'official'), 1):
        if saved and saved['stage'] > stage:
            continue
        data = unpack(d[key])
        epochs, size, lr, head_lr = settings['stages'][stage-1]
        steps = math.ceil(len(data[0])/size)
        total = epochs*steps
        warm = max(1, round(.05*total))
        params = [p for p in model.parameters() if p.requires_grad]
        opt = torch.optim.AdamW([{'params': [p for p in model.encoder.parameters() if p.requires_grad]},
                                 {'params': list(model.head.parameters())}], weight_decay=.01, fused=True)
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
            for j, ix in enumerate(groups(data[0], size, 42+epoch), 1):
                step = epoch*steps+j
                if step <= start:
                    continue
                factor = min(1., step/warm)*(.55+.45*math.cos(math.pi*max(0, step-warm)/(total-warm)))
                for group, peak in zip(opt.param_groups, (lr, head_lr)):
                    group['lr'] = peak*factor
                opt.zero_grad(set_to_none=True)
                loss_sum = 0.
                for _, ids, mask, y in batches(data, ix, args.tokens, d['pad']):
                    with torch.autocast('cuda', dtype=torch.bfloat16):
                        z = model(ids, mask)
                    loss = F.cross_entropy(z, y, reduction='sum')/len(ix)
                    loss.backward()
                    loss_sum += loss.detach()
                torch.nn.utils.clip_grad_norm_(params, 1., error_if_nonfinite=True)
                opt.step()
                if step <= start+3 or step%20 == 0 or step == total:
                    print(f'stage={stage} step={step}/{total} loss={loss_sum.item():.4f} '
                          f'sec/step={(time.monotonic()-t)/(step-start):.3f} '
                          f'peakGiB={torch.cuda.max_memory_allocated()/2**30:.2f}')
                if step%steps == 0 or (stage == 1 and (step == 250 or step%1250 == 0)):
                    evaluate(stage, step)
                if step%250 == 0 or step%steps == 0 or (stage == 1 and step in (20, 50, 150)):
                    save(dict(params=model.adapter(), optimizer=opt.state_dict(), settings=settings,
                              stage=stage, step=step, best=best, cpu=torch.get_rng_state(),
                              gpu=torch.cuda.get_rng_state()), checkpoint)
                    (out/'step.txt').write_text(f'{stage} {step}')
        del opt
    (out/'done.json').write_text(json.dumps(best, indent=2))
    print('DONE', best)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--tokens', type=int, default=2048)
    p.add_argument('--checkpointing', action='store_true')
    run(p.parse_args())
