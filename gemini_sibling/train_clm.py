"""Train Qwen3-4B-Base + LoRA r=16 Class-Tagged Sibling LM for Gemini-Flash (3.6 / 3.7 / 3.8).

Designed for Colab A100/L4 (BF16, zero NF4 quantization noise, ~25-35 min on A100 for 2 epochs).
- Input: gemini_pool.parquet (31,020 rows, class-balanced per epoch), gemini_official_train.parquet (360 rows),
         gemini_official_val.parquet (90 rows).
- Loss:  Standard Causal LM CE strictly on answer text tokens (prefix 'Model: <class>\\n' masked to -100).
- Eval:  After each epoch, computes 3-prefix per-token log-probs on official train (360) and val (90),
         fits 5-fold GroupKFold OOF logistic head on train (360), evaluates strictly zero-leak on val (90),
         and saves portable safetensors LoRA + head JSON.
"""
import argparse
import gc
import hashlib
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from peft import LoraConfig, get_peft_model
from safetensors.torch import save_file
from sklearn.metrics import balanced_accuracy_score, log_loss
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, get_cosine_schedule_with_warmup

from score_and_eval import (
    CLASSES,
    MAX_TEXT_TOKENS,
    MIN_TEXT_TOKENS,
    PREFIX_TMPL,
    extract_token_diff_features,
    fit_calibrated_head,
    predict_head_proba,
)


def build_balanced_indices(models: np.ndarray, seed: int) -> np.ndarray:
    """Upsample minority class (3.7-flash) to match majority class count per epoch for unbiased LM prior."""
    rng = np.random.default_rng(seed)
    by_c = {c: np.flatnonzero(models == c) for c in CLASSES}
    target_n = max(len(v) for v in by_c.values())
    parts = []
    for c in CLASSES:
        idx = by_c[c]
        if len(idx) < target_n:
            extra = rng.choice(idx, size=target_n - len(idx), replace=True)
            parts.append(np.concatenate([idx, extra]))
        else:
            parts.append(idx)
    all_idx = np.concatenate(parts)
    rng.shuffle(all_idx)
    return all_idx


class ClassTaggedDataset(Dataset):
    def __init__(self, encoded_items: list[tuple[list[int], int]]):
        self.items = encoded_items

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        return self.items[i]


def make_collate(pad_id: int):
    def collate(batch):
        max_l = max(len(ids) for ids, _ in batch)
        max_l = ((max_l + 7) // 8) * 8
        n = len(batch)
        input_ids = torch.full((n, max_l), pad_id, dtype=torch.long)
        attention_mask = torch.zeros((n, max_l), dtype=torch.long)
        labels = torch.full((n, max_l), -100, dtype=torch.long)
        for r, (ids, n_pref) in enumerate(batch):
            L = len(ids)
            t = torch.tensor(ids, dtype=torch.long)
            input_ids[r, :L] = t
            attention_mask[r, :L] = 1
            labels[r, n_pref:L] = t[n_pref:]
        return {"input_ids": input_ids, "attention_mask": attention_mask, "labels": labels}

    return collate


@torch.inference_mode()
def score_texts_all_tags(model, tokenizer, texts: list[str], batch_size: int = 8, chunk_tokens: int = 512):
    """Compute exact per-token log-probs (3, T) for every text under each of the 3 Gemini-Flash prefixes."""
    model.eval()
    device = next(model.parameters()).device
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
    pref_ids = [tokenizer(PREFIX_TMPL.format(c=c), add_special_tokens=False).input_ids for c in CLASSES]
    text_ids = [tokenizer(str(t), add_special_tokens=False).input_ids[:MAX_TEXT_TOKENS] for t in texts]

    n = len(texts)
    out = [[None] * 3 for _ in range(n)]
    jobs = sorted(
        [(i, c) for i in range(n) for c in range(3) if len(text_ids[i]) >= MIN_TEXT_TOKENS],
        key=lambda j: (-len(text_ids[j[0]]), j[0], j[1]),
    )
    wt = model.get_output_embeddings().weight

    for start in range(0, len(jobs), batch_size):
        jb = jobs[start : start + batch_size]
        seqs = [(pref_ids[c] + text_ids[i], len(pref_ids[c])) for i, c in jb]
        max_l = max(len(ids) for ids, _ in seqs)
        x = torch.full((len(seqs), max_l), pad_id, dtype=torch.long, device=device)
        att = torch.zeros((len(seqs), max_l), dtype=torch.long, device=device)
        lab = torch.full((len(seqs), max_l), -100, dtype=torch.long, device=device)
        for r, (ids, h) in enumerate(seqs):
            t = torch.tensor(ids, dtype=torch.long, device=device)
            x[r, : len(ids)] = t
            att[r, : len(ids)] = 1
            lab[r, h : len(ids)] = t[h:]

        with torch.autocast("cuda", dtype=torch.bfloat16):
            # Access base transformer hidden states cleanly across PEFT wrapper
            base_m = model.base_model.model.model if hasattr(model, "base_model") else model.model
            h_last = base_m(input_ids=x, attention_mask=att, use_cache=False).last_hidden_state[:, :-1]

        tgt = lab[:, 1:]
        mask = tgt != -100
        row_idx = mask.nonzero(as_tuple=False)[:, 0]
        hs = h_last[mask]
        tg = tgt[mask]
        parts = []
        for a in range(0, len(tg), chunk_tokens):
            logits_chunk = (hs[a : a + chunk_tokens].float() @ wt.float().t())
            lp_chunk = torch.log_softmax(logits_chunk, dim=-1).gather(-1, tg[a : a + chunk_tokens, None])[:, 0]
            parts.append(lp_chunk)
        vals = torch.cat(parts).cpu().numpy()
        rows_np = row_idx.cpu().numpy()
        for r, (i, c) in enumerate(jb):
            v = vals[rows_np == r]
            assert len(v) == len(text_ids[i])
            out[i][c] = v

    feats = np.zeros((n, 39), dtype=np.float64)
    mean_lp = np.zeros((n, 3), dtype=np.float64)
    ok = np.zeros(n, dtype=bool)
    for i in range(n):
        if any(v is None for v in out[i]):
            continue
        lp = np.stack(out[i], axis=0).astype(np.float64)
        if np.isfinite(lp).all():
            feats[i] = extract_token_diff_features(lp)
            mean_lp[i] = lp.mean(axis=1)
            ok[i] = True
    return feats, mean_lp, ok


def export_clean_lora_safetensors(peft_model, out_path: Path):
    """Export LoRA A/B weights in clean portable key format (<module>.lora_A / .lora_B) matching clm_member.py."""
    sd = {}
    for name, param in peft_model.named_parameters():
        if "lora_A" in name or "lora_B" in name:
            # Strip PEFT wrappers ('base_model.model.' and '.default.weight')
            clean = name.replace("base_model.model.", "").replace(".default.weight", "")
            sd[clean] = param.detach().cpu().to(torch.float16).contiguous()
    save_file(sd, str(out_path))
    h = hashlib.sha256(out_path.read_bytes()).hexdigest()
    return len(sd) // 2, h


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--base-model", default="Qwen/Qwen3-4B-Base")
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1.5e-4)
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--lora-alpha", type=int, default=32)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    data_dir = Path(args.data_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    pool_df = pd.read_parquet(data_dir / "gemini_pool.parquet")
    tr_df = pd.read_parquet(data_dir / "gemini_official_train.parquet")
    va_df = pd.read_parquet(data_dir / "gemini_official_val.parquet")

    tokenizer = AutoTokenizer.from_pretrained(args.base_model, use_fast=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    pref_ids = {c: tokenizer(PREFIX_TMPL.format(c=c), add_special_tokens=False).input_ids for c in CLASSES}

    print(f"Tokenizing {len(pool_df)} pool rows (max_text_tokens={MAX_TEXT_TOKENS})...", flush=True)
    pool_texts = pool_df.text.fillna("").astype(str).tolist()
    pool_models = pool_df.model.to_numpy()
    all_encoded = []
    for txt, cls in zip(pool_texts, pool_models):
        t_ids = tokenizer(txt, add_special_tokens=False).input_ids[:MAX_TEXT_TOKENS]
        p_ids = pref_ids[cls]
        all_encoded.append((p_ids + t_ids, len(p_ids)))

    model = AutoModelForCausalLM.from_pretrained(
        args.base_model,
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
        device_map="cuda:0",
    )
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    lora_cfg = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=0.05,
        bias="none",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_cfg)
    model.print_trainable_parameters()

    # Estimate total optimizer steps across balanced epochs
    n_per_epoch = len(build_balanced_indices(pool_models, args.seed))
    steps_per_epoch = math.ceil(n_per_epoch / (args.batch_size * args.grad_accum))
    total_steps = steps_per_epoch * args.epochs
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    scheduler = get_cosine_schedule_with_warmup(
        optimizer, num_warmup_steps=max(20, int(0.05 * total_steps)), num_training_steps=total_steps
    )
    collate_fn = make_collate(tokenizer.pad_token_id)

    y_tr = np.array([CLASSES.index(m) for m in tr_df.model], dtype=np.int64)
    g_tr = tr_df.prompt_id.astype(str).to_numpy()
    y_va = np.array([CLASSES.index(m) for m in va_df.model], dtype=np.int64)

    best_va_ba = -1.0
    history = []
    global_step = 0

    for ep in range(1, args.epochs + 1):
        t_ep = time.time()
        ep_idx = build_balanced_indices(pool_models, args.seed + ep)
        ds = ClassTaggedDataset([all_encoded[i] for i in ep_idx])
        dl = DataLoader(ds, batch_size=args.batch_size, shuffle=False, num_workers=2, collate_fn=collate_fn, pin_memory=True)

        model.train()
        optimizer.zero_grad(set_to_none=True)
        run_loss = 0.0
        micro = 0
        for step_i, batch in enumerate(dl, 1):
            batch = {k: v.cuda(non_blocking=True) for k, v in batch.items()}
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = model(**batch).loss / args.grad_accum
            loss.backward()
            run_loss += loss.item()
            micro += 1
            if micro == args.grad_accum or step_i == len(dl):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1
                if global_step % 100 == 0 or step_i == len(dl):
                    print(
                        f"[ep {ep}/{args.epochs} step {global_step}/{total_steps}] "
                        f"loss={run_loss:.4f} lr={scheduler.get_last_lr()[0]:.2e} elapsed={time.time()-t_ep:.0f}s",
                        flush=True,
                    )
                run_loss = 0.0
                micro = 0

        # Evaluate epoch on official train (360) and val (90)
        torch.cuda.empty_cache()
        X_tr, mlp_tr, ok_tr = score_texts_all_tags(model, tokenizer, tr_df.text.tolist(), batch_size=8)
        X_va, mlp_va, ok_va = score_texts_all_tags(model, tokenizer, va_df.text.tolist(), batch_size=8)
        assert ok_tr.all() and ok_va.all(), f"Non-finite scores: tr={ok_tr.sum()}/{len(ok_tr)} va={ok_va.sum()}/{len(ok_va)}"

        head, oof_tr = fit_calibrated_head(X_tr, y_tr, g_tr)
        p_va = predict_head_proba(X_va, head)
        va_ba = float(balanced_accuracy_score(y_va, p_va.argmax(axis=1)))
        va_ll = float(log_loss(y_va, np.clip(p_va, 1e-12, 1.0), labels=[0, 1, 2]))
        raw_va_ba = float(balanced_accuracy_score(y_va, mlp_va.argmax(axis=1)))

        ep_dir = out_dir / f"epoch_{ep}"
        ep_dir.mkdir(parents=True, exist_ok=True)
        n_mod, sha = export_clean_lora_safetensors(model, ep_dir / "ntl_gemini_classlm_adapter.safetensors")
        head.update({
            "lora_scale": float(args.lora_alpha / args.lora_r),
            "lora_modules": int(n_mod),
            "adapter_sha256": sha,
            "prefix_ids": [pref_ids[c] for c in CLASSES],
            "val90_ba": va_ba,
            "val90_raw_mean_lp_ba": raw_va_ba,
            "val90_logloss": va_ll,
        })
        (ep_dir / "ntl_gemini_classlm_head.json").write_text(json.dumps(head, indent=2), encoding="utf-8")
        np.savez_compressed(
            ep_dir / "scores_official.npz",
            train_ids=tr_df.id.astype(str).to_numpy(),
            train_feats=X_tr,
            train_mean_lp=mlp_tr,
            train_oof_p=oof_tr,
            val_ids=va_df.id.astype(str).to_numpy(),
            val_feats=X_va,
            val_mean_lp=mlp_va,
            val_p=p_va,
            classes=np.asarray(CLASSES),
        )
        rec = {
            "epoch": ep,
            "oof360_ba": round(head["oof_ba"], 5),
            "oof360_ll": round(head["oof_logloss"], 5),
            "val90_raw_ba": round(raw_va_ba, 5),
            "val90_cal_ba": round(va_ba, 5),
            "val90_cal_ll": round(va_ll, 5),
            "elapsed_s": round(time.time() - t_ep, 1),
        }
        history.append(rec)
        print(f"=== EPOCH {ep} EVAL: {json.dumps(rec)} ===", flush=True)
        if va_ba > best_va_ba:
            best_va_ba = va_ba
            (out_dir / "best_epoch.json").write_text(json.dumps(rec, indent=2), encoding="utf-8")
        gc.collect()
        torch.cuda.empty_cache()

    (out_dir / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    print("Training complete!", flush=True)


if __name__ == "__main__":
    main()
