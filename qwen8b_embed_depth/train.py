"""Two-stage Native Qwen3-Embedding-8B 8-depth last-token INT8/FP8 LoRA training.

Follows the concyclics 0.679 Native Multi-Depth Embedding recipe:
- Native prompt template: "Instruct: ...\\nQuery: {text}" + trailing <|endoftext|> (151643)
- 8 depths [3, 6, 9, 12, 18, 24, 30, 36] last-token pooling -> per-depth LayerNorm -> concat (32,768)
- Dual heads: plain Linear(32768, 18) + centered Linear(32768, 18)
- Stage 1 (Open Pool v20 200k): 2 epochs, eff_bs=64, adapter_lr=2e-4, head_lr=5e-4, LS=0.05, class_weights(cap=5)
- Stage 2 (Official 2,159): 2 epochs, 4 prompt groups/step, adapter_lr=5e-5, head_lr=5e-4,
  ce_centered loss = L_plain + 0.5 * L_centered (LS=0.05, class_weights(cap=5))
"""
import argparse
import json
import math
import os
import random
import shutil
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, set_seed

from data import INSTRUCTION, encode, load
from model import build_model


def compute_class_weights(ys: torch.Tensor, classes: int = 18, cap: float = 5.0) -> torch.Tensor:
    counts = torch.bincount(ys, minlength=classes).float()
    assert len(counts) == classes and (counts > 0).all()
    w = torch.clamp(len(ys) / (classes * counts), max=cap)
    w = w / w[ys].mean()
    return w


def external_batches(xs, size, seed):
    rng = random.Random(seed)
    order = list(range(len(xs)))
    rng.shuffle(order)
    batches = []
    for i in range(0, len(order), size * 64):
        window = sorted(order[i:i + size * 64], key=lambda j: len(xs[j]), reverse=True)
        batches.extend(window[j:j + size] for j in range(0, len(window), size))
    rng.shuffle(batches)
    return batches


def official_group_steps(prompts, groups_per_update, seed):
    by_prompt = defaultdict(list)
    for idx, pid in enumerate(prompts):
        by_prompt[pid].append(idx)
    pids = sorted(by_prompt.keys())
    rng = random.Random(seed)
    rng.shuffle(pids)
    steps = []
    for i in range(0, len(pids), groups_per_update):
        chunk = pids[i:i + groups_per_update]
        steps.append([by_prompt[pid] for pid in chunk])
    return steps


def cosine_factor(step: int, total: int, warm: int) -> float:
    if step <= warm:
        return step / max(1, warm)
    progress = (step - warm) / max(1, total - warm)
    return 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))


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
    tok.padding_side = 'right'
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    assert isinstance(pad_id, int)
    print('Encoding native template', len(pool), len(train), len(val), 'max_len', args.max_length, 'pad_id', pad_id, flush=True)
    ext = encode(pool, tok, labels, max_length=args.max_length)
    official = encode(train, tok, labels, max_length=args.max_length)
    valid = encode(val, tok, labels, max_length=args.max_length)
    del pool, train

    mem = torch.cuda.get_device_properties(0).total_memory / 2**30
    budget = args.tokens or (6144 if mem >= 35 else 4096)
    model = build_model(args.base, quant=args.quant, head_dropout=0.1)
    if mem < 35 or args.checkpointing:
        model.encoder.enable_input_require_grads()
        model.encoder.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
    print('GPU', torch.cuda.get_device_name(), 'quant', args.quant, 'token budget', budget,
          'checkpointing', bool(mem < 35 or args.checkpointing), 'depths', model.head.depths, flush=True)
    model.encoder.print_trainable_parameters()

    params = {k: v for k, v in model.named_parameters() if v.requires_grad}
    settings = dict(
        recipe='native_q8_multidepth_0679',
        base='Qwen/Qwen3-Embedding-8B',
        quant=args.quant,
        instruction=INSTRUCTION,
        pooling='last',
        depths=model.head.depths,
        readout_width=model.head.feature_dim,
        head_dropout=0.1,
        max_length=args.max_length,
        pad_id=pad_id,
        labels=labels,
        label_smoothing=0.05,
        class_weight_cap=5.0,
        centered_coefficient=0.5,
        warmup_fraction=0.1,
        seed=42,
        stage1=dict(epochs=args.s1_epochs, eff_bs=64, adapter_lr=2e-4, head_lr=5e-4),
        stage2=dict(epochs=args.s2_epochs, groups_per_update=4, adapter_lr=5e-5, head_lr=5e-4),
    )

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

    def pad_tensor(xs, indexes):
        width = (max(len(xs[j]) for j in indexes) + 7) // 8 * 8
        ids = torch.full((len(indexes), width), pad_id, dtype=torch.long)
        mask = torch.zeros_like(ids)
        for row, j in enumerate(indexes):
            ids[row, :len(xs[j])] = xs[j]
            mask[row, :len(xs[j])] = 1
        return ids.cuda(), mask.cuda()

    def micro_iter(xs, ys, indexes, max_tokens):
        width = (max(len(xs[j]) for j in indexes) + 7) // 8 * 8
        count = max(1, max_tokens // width)
        for i in range(0, len(indexes), count):
            ix = indexes[i:i + count]
            ids, mask = pad_tensor(xs, ix)
            yield ix, ids, mask, ys[ix].cuda()

    @torch.no_grad()
    def evaluate(stage, step):
        model.eval()
        xs, y, val_prompts = valid
        plain_all = torch.empty(len(val), 18)
        cent_all = torch.empty(len(val), 18)
        order = sorted(range(len(val)), key=lambda j: len(xs[j]))
        for i in range(0, len(order), 32):
            for ix, ids, mask, _ in micro_iter(xs, y, order[i:i + 32], max(budget, 4096)):
                with torch.autocast('cuda', dtype=torch.bfloat16):
                    p_z, c_z = model(ids, mask, return_both=True)
                plain_all[ix] = p_z.float().cpu()
                cent_all[ix] = c_z.float().cpu()
        assert plain_all.isfinite().all() and cent_all.isfinite().all()

        def score_logits(z):
            ok = z.argmax(1) == y
            rec = [ok[y == i].float().mean().item() for i in range(18)]
            return sum(rec) / 18, ok.float().mean().item(), F.cross_entropy(z, y).item(), rec

        plain_ba, plain_acc, plain_loss, plain_rec = score_logits(plain_all)
        cbias = model.head.centered.bias.detach().float().cpu()
        rel_all = cent_all.clone()
        by_p = defaultdict(list)
        for i, pid in enumerate(val_prompts):
            by_p[pid].append(i)
        for idxs in by_p.values():
            if len(idxs) >= 2:
                idx_t = torch.tensor(idxs, dtype=torch.long)
                rel_all[idx_t] = cent_all[idx_t] - cent_all[idx_t].mean(dim=0, keepdim=True) + cbias
        cent_ba, _, cent_loss, _ = score_logits(rel_all)
        blend_lp = 0.5 * F.log_softmax(plain_all, dim=1) + 0.5 * F.log_softmax(rel_all, dim=1)
        blend_ba, _, blend_loss, _ = score_logits(blend_lp)

        name = f's{stage}_{step:05d}'
        metrics = dict(
            name=name,
            balanced_accuracy=plain_ba,
            accuracy=plain_acc,
            loss=plain_loss,
            centered_ba=cent_ba,
            centered_loss=cent_loss,
            blend50_ba=blend_ba,
            blend50_loss=blend_loss,
            recall=dict(zip(labels, plain_rec)),
        )
        print(json.dumps(metrics), flush=True)
        with (out / 'metrics.jsonl').open('a') as f:
            print(json.dumps(metrics), file=f)
        np.savez_compressed(
            out / (name + '.npz'),
            logits=plain_all.numpy(),
            centered_logits=cent_all.numpy(),
            centered_bias=cbias.numpy(),
            ids=[r['id'] for r in val],
            prompt_ids=val_prompts,
            classes=labels,
            y=y.numpy(),
        )
        # Select Stage 1 best by plain_ba, Stage 2 best by blend50_ba (or plain_ba tie-break)
        sel_score = plain_ba if stage == 1 else blend_ba
        sel_loss = plain_loss if stage == 1 else blend_loss
        updated_best = []
        if stage not in best or (sel_score, -sel_loss) > tuple(best[stage][:2]):
            best[stage] = [sel_score, -sel_loss, name, plain_ba, blend_ba]
            dst = out / f'best_s{stage}'
            model.encoder.save_pretrained(dst, save_embedding_layers=False)
            torch.save(model.head.state_dict(), dst / 'head.pt')
            (dst / 'settings.json').write_text(json.dumps(settings, indent=2))
            (dst / 'metrics.json').write_text(json.dumps(metrics, indent=2))
            updated_best.append(f'best_s{stage}')
        sync_backup(out, backup, files=('metrics.jsonl', name + '.npz'), dirs=updated_best)
        model.train()

    def save_ckpt(stage, step, opt):
        tmp = out / 'writing.pt'
        torch.save(
            dict(
                params={k: v.detach() for k, v in params.items()},
                optimizer=opt.state_dict(),
                settings=settings,
                stage=stage,
                step=step,
                best=best,
                cpu=torch.get_rng_state(),
                gpu=torch.cuda.get_rng_state(),
            ),
            tmp,
        )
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
        if stage == 2 or step in (50, 150) or step % 500 == 0:
            sync_backup(out, backup, files=sync_files)

    # ---------------- STAGE 1: External Open Pool v20 (200k) ----------------
    if not (saved and saved['stage'] > 1):
        xs, ys, _ = ext
        cls_w = compute_class_weights(ys, 18, 5.0).cuda()
        epochs = settings['stage1']['epochs']
        eff_bs = settings['stage1']['eff_bs']
        adapter_lr = settings['stage1']['adapter_lr']
        head_lr = settings['stage1']['head_lr']
        steps_per_ep = math.ceil(len(xs) / eff_bs)
        total = epochs * steps_per_ep
        warm = max(1, round(0.1 * total))
        eval_interval = max(1, steps_per_ep // 2)  # every 0.5 epoch (1562 steps)

        s1_lora = [p for p in model.encoder.parameters() if p.requires_grad]
        s1_head = list(model.head.norms.parameters()) + list(model.head.plain.parameters())
        s1_active = s1_lora + s1_head
        opt = torch.optim.AdamW(
            [{'params': s1_lora}, {'params': s1_head}],
            weight_decay=0.01,
            fused=True,
        )
        start = 0
        if saved and saved['stage'] == 1:
            opt.load_state_dict(saved['optimizer'])
            torch.set_rng_state(saved['cpu'])
            torch.cuda.set_rng_state(saved['gpu'])
            start = saved['step']
            saved = None

        model.train()
        t = time.monotonic()
        for epoch in range(epochs):
            for j, ix in enumerate(external_batches(xs, eff_bs, 42 + epoch), 1):
                step = epoch * steps_per_ep + j
                if step <= start:
                    continue
                factor = cosine_factor(step, total, warm)
                for group, peak in zip(opt.param_groups, (adapter_lr, head_lr)):
                    group['lr'] = peak * factor
                opt.zero_grad(set_to_none=True)
                loss_sum = 0.0
                w_denom = cls_w[ys[ix].cuda()].sum()
                for _, ids, mask, y_b in micro_iter(xs, ys, ix, budget):
                    with torch.autocast('cuda', dtype=torch.bfloat16):
                        z = model(ids, mask, return_both=False).float()
                    loss = F.cross_entropy(z, y_b, weight=cls_w, label_smoothing=0.05, reduction='sum') / w_denom
                    loss.backward()
                    loss_sum += loss.detach().item()
                torch.nn.utils.clip_grad_norm_(s1_active, 1.0, error_if_nonfinite=True)
                opt.step()
                if step <= start + 3 or step % 20 == 0 or step == total:
                    print(
                        f'stage=1 step={step}/{total} loss={loss_sum:.4f} '
                        f'sec/step={(time.monotonic() - t) / (step - start):.3f} '
                        f'peakGB={torch.cuda.max_memory_allocated() / 1e9:.1f}',
                        flush=True,
                    )
                if step % steps_per_ep == 0 or step % eval_interval == 0:
                    evaluate(1, step)
                if step % 250 == 0 or step % steps_per_ep == 0 or step in (50, 150):
                    save_ckpt(1, step, opt)
        del opt

    # ---------------- STAGE 2: Official 2,159 with ce_centered ----------------
    if not (saved and saved['stage'] > 2):
        # Stage 2 processes full prompt groups (up to ~7,200 tokens); enable checkpointing for safety.
        if not (mem < 35 or args.checkpointing):
            model.encoder.enable_input_require_grads()
            model.encoder.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
            print('Stage 2: enabled gradient checkpointing for full prompt-group batches', flush=True)
        xs, ys, off_prompts = official
        cls_w = compute_class_weights(ys, 18, 5.0).cuda()
        epochs = settings['stage2']['epochs']
        g_per_upd = settings['stage2']['groups_per_update']
        adapter_lr = settings['stage2']['adapter_lr']
        head_lr = settings['stage2']['head_lr']
        c_coef = settings['centered_coefficient']

        if not (saved and saved['stage'] == 2):
            model.head.start_official_finish()
            print('Stage 2 init: copied plain head -> centered head', flush=True)

        ep_steps_list = [official_group_steps(off_prompts, g_per_upd, 42 + ep) for ep in range(epochs)]
        steps_per_ep = len(ep_steps_list[0])
        total = sum(len(s) for s in ep_steps_list)
        warm = max(1, round(0.1 * total))

        s2_lora = [p for p in model.encoder.parameters() if p.requires_grad]
        s2_head = list(model.head.parameters())
        s2_active = s2_lora + s2_head
        opt = torch.optim.AdamW(
            [{'params': s2_lora}, {'params': s2_head}],
            weight_decay=0.01,
            fused=True,
        )
        start = 0
        if saved and saved['stage'] == 2:
            opt.load_state_dict(saved['optimizer'])
            torch.set_rng_state(saved['cpu'])
            torch.cuda.set_rng_state(saved['gpu'])
            start = saved['step']
            saved = None

        model.train()
        t = time.monotonic()
        step = 0
        for epoch, group_batches in enumerate(ep_steps_list):
            for group_list in group_batches:
                step += 1
                if step <= start:
                    continue
                factor = cosine_factor(step, total, warm)
                for group, peak in zip(opt.param_groups, (adapter_lr, head_lr)):
                    group['lr'] = peak * factor
                opt.zero_grad(set_to_none=True)
                total_rows = sum(len(g) for g in group_list)
                loss_plain_acc = 0.0
                loss_cent_acc = 0.0
                for g in group_list:
                    # One prompt group (~18 rows) runs together so group-mean centering has exact gradients.
                    ids, mask = pad_tensor(xs, g)
                    y_g = ys[g].cuda()
                    with torch.autocast('cuda', dtype=torch.bfloat16):
                        p_z, c_z = model(ids, mask, return_both=True)
                    p_z = p_z.float()
                    c_z = c_z.float()
                    l_plain = F.cross_entropy(p_z, y_g, weight=cls_w, label_smoothing=0.05, reduction='mean')
                    if len(g) >= 2:
                        rel_z = c_z - c_z.mean(dim=0, keepdim=True) + model.head.centered.bias.float()
                        l_cent = F.cross_entropy(rel_z, y_g, weight=cls_w, label_smoothing=0.05, reduction='mean')
                    else:
                        l_cent = c_z.sum() * 0.0
                    w_frac = len(g) / total_rows
                    total_l = (l_plain + c_coef * l_cent) * w_frac
                    total_l.backward()
                    loss_plain_acc += l_plain.detach().item() * w_frac
                    loss_cent_acc += l_cent.detach().item() * w_frac
                torch.nn.utils.clip_grad_norm_(s2_active, 1.0, error_if_nonfinite=True)
                opt.step()
                if step <= start + 3 or step % 5 == 0 or step == total:
                    print(
                        f'stage=2 step={step}/{total} loss={loss_plain_acc + c_coef * loss_cent_acc:.4f} '
                        f'plain={loss_plain_acc:.4f} cent={loss_cent_acc:.4f} '
                        f'sec/step={(time.monotonic() - t) / (step - start):.3f} '
                        f'peakGB={torch.cuda.max_memory_allocated() / 1e9:.1f}',
                        flush=True,
                    )
            evaluate(2, step)
            save_ckpt(2, step, opt)
        del opt

    (out / 'done.json').write_text(json.dumps(best, indent=2))
    sync_backup(out, backup, files=('done.json', 'metrics.jsonl', 'settings.json', 'step.txt'),
                dirs=('best_s1', 'best_s2'))
    print('DONE', best, flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--quant', choices=['fp8', 'int8_ao', 'int8_bnb', 'bf16'], default='int8_ao')
    p.add_argument('--base', default='qwen_embed')
    p.add_argument('--data', default='.')
    p.add_argument('--out', default='qwen_embed_depth_run')
    p.add_argument('--backup-dir', default='')
    p.add_argument('--tokens', type=int)
    p.add_argument('--max-length', type=int, default=512)
    p.add_argument('--s1-epochs', type=int, default=2)
    p.add_argument('--s2-epochs', type=int, default=2)
    p.add_argument('--checkpointing', action='store_true')
    run(p.parse_args())
