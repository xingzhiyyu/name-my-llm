"""Two-stage Meta-Llama-3.1-8B LoRA training. Usage from /content: python -u train.py."""
import argparse
import json
import math
import os
import random
import shutil
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, set_seed

from data import encode, load
from model import Classifier, backbone


def groups(xs, size, seed):
    rng = random.Random(seed)
    order = list(range(len(xs)))
    rng.shuffle(order)
    # Sort within random windows to reduce padding while varying batch partners.
    batches = []
    for i in range(0, len(order), size * 64):
        window = sorted(order[i:i + size * 64], key=lambda j: len(xs[j]), reverse=True)
        batches.extend(window[j:j + size] for j in range(0, len(window), size))
    rng.shuffle(batches)
    return batches


def copy_atomic(src: Path, dst: Path):
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.name + '.tmp')
    shutil.copyfile(src, tmp)
    os.replace(tmp, dst)


def sync_dir_to_backup(src_dir: Path, dst_dir: Path):
    dst_dir.parent.mkdir(parents=True, exist_ok=True)
    tmp_dir = dst_dir.with_name(dst_dir.name + '.tmp')
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)
    shutil.copytree(src_dir, tmp_dir)
    if dst_dir.exists():
        shutil.rmtree(dst_dir)
    os.replace(tmp_dir, dst_dir)


def sync_backup(out: Path, backup: Path | None, files=(), dirs=()):
    if backup is None:
        return
    try:
        backup.mkdir(parents=True, exist_ok=True)
        for name in files:
            src = out / name
            if src.exists():
                copy_atomic(src, backup / name)
        for name in dirs:
            src = out / name
            if src.is_dir():
                sync_dir_to_backup(src, backup / name)
        print('BACKUP_SYNC_OK', str(backup), list(files), list(dirs), flush=True)
    except Exception as exc:
        print('BACKUP_SYNC_WARN', type(exc).__name__, str(exc)[:160], flush=True)


def run(args):
    set_seed(42)
    out = Path(args.out)
    out.mkdir(exist_ok=True, parents=True)
    backup = Path(args.backup_dir) if args.backup_dir else None
    checkpoint = out / 'resume.pt'
    if (out / 'done.json').exists():
        raise ValueError('Already completed')
    if not checkpoint.exists() and backup and (backup / 'resume.pt').exists():
        print('Restoring state from backup', backup, flush=True)
        for item in backup.iterdir():
            if item.name.endswith('.tmp'):
                continue
            target = out / item.name
            if item.is_dir():
                if target.exists():
                    shutil.rmtree(target)
                shutil.copytree(item, target)
            elif item.is_file():
                shutil.copyfile(item, target)
    pool, train, val, labels = load(Path(args.data))
    tok = AutoTokenizer.from_pretrained(args.base, local_files_only=True)
    pad_id = tok.eos_token_id
    assert isinstance(pad_id, int)
    print('Encoding', len(pool), len(train), len(val), flush=True)
    ext, official, valid = [encode(rows, tok, labels) for rows in (pool, train, val)]
    del pool, train
    mem = torch.cuda.get_device_properties(0).total_memory / 2**30
    budget = args.tokens or (4608 if mem >= 70 else 2048 if mem >= 35 else 1024)
    model = Classifier(backbone(args.base), args.mode).cuda()
    if mem < 35 or args.checkpointing:
        model.encoder.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
    print('GPU', torch.cuda.get_device_name(), 'token budget', budget, 'depths', model.head.depths, flush=True)
    model.encoder.print_trainable_parameters()
    params = {k: v for k, v in model.named_parameters() if v.requires_grad}
    settings = dict(mode=args.mode, base='unsloth/Meta-Llama-3.1-8B', labels=labels,
                    depths=model.head.depths, max_length=1024, tail=256, seed=42,
                    stages=[[1, 32, 1e-4, 8e-4], [3, 16, 1e-5, 8e-5]])
    saved = None
    best = {}
    if checkpoint.exists():
        saved = torch.load(checkpoint, map_location='cpu', weights_only=True)
        assert saved['settings'] == settings and params.keys() == saved['params'].keys()
        with torch.no_grad():
            for k, v in params.items():
                v.copy_(saved['params'][k])
        best = saved['best']
        print('Resuming', saved['stage'], saved['step'], flush=True)
    (out / 'settings.json').write_text(json.dumps(settings, indent=2))
    sync_backup(out, backup, files=('settings.json',))

    def batches(data, indexes):
        xs, ys = data
        width = (max(len(xs[j]) for j in indexes) + 7) // 8 * 8
        count = max(1, budget // width)
        for i in range(0, len(indexes), count):
            ix = indexes[i:i + count]
            ids = torch.full((len(ix), width), pad_id, dtype=torch.long)
            mask = torch.zeros_like(ids)
            for row, j in enumerate(ix):
                ids[row, :len(xs[j])] = xs[j]
                mask[row, :len(xs[j])] = 1
            with torch.autocast('cuda', dtype=torch.bfloat16):
                logits = model(ids.cuda(), mask.cuda()).float()
            yield ix, logits, ys[ix].cuda()

    @torch.no_grad()
    def evaluate(stage, step):
        model.eval()
        logits = torch.empty(len(val), 18)
        order = sorted(range(len(val)), key=lambda j: len(valid[0][j]))
        for i in range(0, len(order), 32):
            for ix, z, _ in batches(valid, order[i:i + 32]):
                logits[ix] = z.cpu()
        assert logits.isfinite().all()
        y = valid[1]
        ok = logits.argmax(1) == y
        recall = [ok[y == i].float().mean().item() for i in range(18)]
        score = sum(recall) / 18
        loss = F.cross_entropy(logits, y).item()
        name = f's{stage}_{step:05d}'
        metrics = dict(name=name, balanced_accuracy=score, accuracy=ok.float().mean().item(),
                       loss=loss, recall=dict(zip(labels, recall)))
        if args.mode == 'depth':
            metrics.update(mix=model.head.mix.softmax(0).tolist(),
                           temperature=(-model.head.log_scale.clamp(0, math.log(100.))).exp().item())
        print(json.dumps(metrics), flush=True)
        with (out / 'metrics.jsonl').open('a') as f:
            print(json.dumps(metrics), file=f)
        np.savez_compressed(out / (name + '.npz'), logits=logits.numpy(), ids=[r['id'] for r in val],
                            classes=labels, y=y.numpy())
        updated_best = []
        if stage not in best or (score, -loss) > tuple(best[stage][:2]):
            best[stage] = [score, -loss, name]
            dst = out / f'best_s{stage}'
            model.encoder.save_pretrained(dst, save_embedding_layers=False)
            torch.save(model.head.state_dict(), dst / 'head.pt')
            (dst / 'settings.json').write_text(json.dumps(settings, indent=2))
            (dst / 'metrics.json').write_text(json.dumps(metrics, indent=2))
            updated_best.append(f'best_s{stage}')
        sync_backup(out, backup, files=('metrics.jsonl', name + '.npz'), dirs=updated_best)
        model.train()

    for stage, data in enumerate((ext, official), 1):
        if saved and saved['stage'] > stage:
            continue
        epochs, size, lr, head_lr = settings['stages'][stage - 1]
        steps = math.ceil(len(data[0]) / size)
        total = epochs * steps
        warm = max(1, round(.05 * total))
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
            for j, ix in enumerate(groups(data[0], size, 42 + epoch), 1):
                step = epoch * steps + j
                if step <= start:
                    continue
                factor = min(1., step / warm) * (.55 + .45 * math.cos(math.pi * max(0, step - warm) / (total - warm)))
                for group, peak in zip(opt.param_groups, (lr, head_lr)):
                    group['lr'] = peak * factor
                opt.zero_grad(set_to_none=True)
                loss_sum = 0.
                for _, z, y in batches(data, ix):
                    loss = F.cross_entropy(z, y, reduction='sum') / len(ix)
                    loss.backward()
                    loss_sum += loss.detach()
                torch.nn.utils.clip_grad_norm_(list(params.values()), 1., error_if_nonfinite=True)
                opt.step()
                if step <= start + 3 or step % 20 == 0 or step == total:
                    print(f'stage={stage} step={step}/{total} loss={loss_sum.item():.4f} '
                          f'sec/step={(time.monotonic() - t) / (step - start):.3f} '
                          f'peakGB={torch.cuda.max_memory_allocated() / 1e9:.1f}', flush=True)
                if step % steps == 0 or (stage == 1 and step % 1250 == 0):
                    evaluate(stage, step)
                if step % 250 == 0 or step % steps == 0 or (stage == 1 and step in (50, 150)):
                    tmp = out / 'writing.pt'
                    torch.save(dict(params={k: v.detach() for k, v in params.items()}, optimizer=opt.state_dict(),
                                    settings=settings, stage=stage, step=step, best=best, cpu=torch.get_rng_state(),
                                    gpu=torch.cuda.get_rng_state()), tmp)
                    tmp.replace(checkpoint)
                    sync_files = ['resume.pt', 'step.txt']
                    if stage == 1 and step == 50:
                        first = out / 'first50.pt'
                        if not first.exists():
                            try:
                                first.hardlink_to(checkpoint)
                            except OSError:
                                shutil.copyfile(checkpoint, first)
                        sync_files.append('first50.pt')
                    (out / 'step.txt').write_text(f'{stage} {step}')
                    if stage == 2 or step in (50, 150) or step % 500 == 0 or step % steps == 0:
                        sync_backup(out, backup, files=sync_files)
        del opt
    (out / 'done.json').write_text(json.dumps(best, indent=2))
    sync_backup(out, backup, files=('done.json', 'metrics.jsonl', 'settings.json', 'step.txt'),
                dirs=('best_s1', 'best_s2'))
    print('DONE', best, flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--mode', choices=['depth', 'mean'], default='depth')
    p.add_argument('--base', default='llama')
    p.add_argument('--data', default='.')
    p.add_argument('--out', default='llama_depth_run')
    p.add_argument('--backup-dir', default='')
    p.add_argument('--tokens', type=int)
    p.add_argument('--checkpointing', action='store_true')
    run(p.parse_args())
