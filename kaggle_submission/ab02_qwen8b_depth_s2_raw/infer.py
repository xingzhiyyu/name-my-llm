"""AB02. Qwen8B-Depth S2 (s2_00135) alone, raw logits argmax, no postprocessing."""
import gc
import json
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
from safetensors.torch import load_file
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoTokenizer, Qwen3Model

BATCH_SIZE = 8


def merge_lora_inplace(model, sd: dict, scale: float, prefixes: tuple[str, ...], expected_pairs: int):
    mods = dict(model.named_modules())
    merged = 0
    for k, a_mat in sd.items():
        if ".lora_A." not in k:
            continue
        b_key = k.replace(".lora_A.", ".lora_B.")
        if b_key not in sd:
            raise KeyError(f"Missing lora_B pair for {k}")
        b_mat = sd[b_key]
        raw = k.split(".lora_A.")[0]
        target = None
        for pref in prefixes:
            if raw.startswith(pref):
                cand = raw[len(pref):]
                if cand in mods:
                    target = cand
                    break
        if target is None and raw in mods:
            target = raw
        if target is None:
            raise KeyError(f"Could not match LoRA key {k} to any module in model")
        weight = mods[target].weight
        delta = ((b_mat.to(weight.device, torch.float32) @ a_mat.to(weight.device, torch.float32)) * scale).to(
            weight.dtype
        )
        weight.data.add_(delta)
        merged += 1
    assert merged == expected_pairs, f"Expected {expected_pairs} LoRA pairs merged, got {merged}"
    print(f"Merged {merged} LoRA pairs in-place (scale={scale})", flush=True)


def encode_head_tail(texts: list[str], tokenizer, max_len: int = 1024, head: int = 768, tail: int = 256):
    encoded = []
    eos = tokenizer.eos_token_id
    for start in range(0, len(texts), 256):
        batch = tokenizer(
            list(texts[start : start + 256]),
            add_special_tokens=False,
            truncation=False,
            return_attention_mask=False,
        )["input_ids"]
        for ids in batch:
            if not ids:
                ids = [eos]
            elif len(ids) > max_len:
                ids = ids[:head] + ids[-tail:]
            encoded.append(ids)
    return encoded


def pad_batch(seqs: list[list[int]], pad_id: int, device):
    max_l = max(len(s) for s in seqs)
    max_l = ((max_l + 7) // 8) * 8
    input_ids = torch.full((len(seqs), max_l), pad_id, dtype=torch.long, device=device)
    attn_mask = torch.zeros((len(seqs), max_l), dtype=torch.long, device=device)
    for r_i, s in enumerate(seqs):
        l = len(s)
        input_ids[r_i, :l] = torch.tensor(s, dtype=torch.long, device=device)
        attn_mask[r_i, :l] = 1
    return input_ids, attn_mask


@torch.inference_mode()
def predict_qwen8b_depth_logits(texts: list[str], base_dir: Path, adapter_dir: Path) -> tuple[np.ndarray, list[str]]:
    t0 = time.time()
    settings = json.loads((adapter_dir / "settings.json").read_text())
    labels = settings["labels"]
    depths = settings["depths"]
    max_len = int(settings.get("max_length", 1024))
    tail = int(settings.get("tail", 256))
    head = max_len - tail
    assert len(set(labels)) == len(labels) == 18, f"Unexpected labels: {labels}"
    assert depths == [6, 12, 18, 24, 30, 36], f"Unexpected depths: {depths}"

    acfg = json.loads((adapter_dir / "adapter_config.json").read_text())
    scale = float(acfg["lora_alpha"]) / float(acfg["r"])

    n_gpus = torch.cuda.device_count()
    gpu_names = [torch.cuda.get_device_name(i) for i in range(n_gpus)]
    print(f"GPUs ({n_gpus}): {gpu_names} | base={base_dir} | adapter={adapter_dir}", flush=True)

    tok = AutoTokenizer.from_pretrained(base_dir, use_fast=True, local_files_only=True)
    pad_id = tok.eos_token_id if tok.eos_token_id is not None else tok.pad_token_id
    encoded = encode_head_tail(texts, tok, max_len=max_len, head=head, tail=tail)

    model = Qwen3Model.from_pretrained(
        base_dir,
        dtype=torch.float16,
        attn_implementation="sdpa",
        use_cache=False,
        device_map="auto",
        local_files_only=True,
    ).eval()
    sd = load_file(str(adapter_dir / "adapter_model.safetensors"))
    merge_lora_inplace(
        model,
        sd,
        scale,
        prefixes=("base_model.model.", "base_model.model.model.", "model."),
        expected_pairs=252,
    )
    del sd
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    head_sd = torch.load(adapter_dir / "head.pt", map_location="cpu", weights_only=True)
    width = int(head_sd["weight"].shape[1])
    head_dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    norms = nn.ModuleList(nn.LayerNorm(width) for _ in depths)
    for i in range(len(depths)):
        norms[i].load_state_dict({"weight": head_sd[f"norms.{i}.weight"], "bias": head_sd[f"norms.{i}.bias"]})
    norms = norms.to(head_dev, dtype=torch.float32).eval()
    mix_w = head_sd["mix"].to(head_dev, dtype=torch.float32).softmax(0)
    gate_w = head_sd["gate.weight"].to(head_dev, dtype=torch.float32)
    cls_w = F.normalize(head_sd["weight"].to(head_dev, dtype=torch.float32), dim=-1)
    scale_val = float(head_sd["log_scale"].float().clamp(0.0, math.log(100.0)).exp().item())

    in_dev = model.embed_tokens.weight.device
    order = np.argsort([len(s) for s in encoded], kind="stable")
    logits = np.zeros((len(texts), len(labels)), dtype=np.float32)
    ovf_batches = 0

    def forward_batch(seqs):
        input_ids, attn_mask = pad_batch(seqs, pad_id, in_dev)
        acc = [None]

        def make_hook(slot_idx):
            def hook(_mod, _inp, output):
                x = output[0] if isinstance(output, tuple) else output
                h_i = mix_w[slot_idx] * norms[slot_idx](x.to(head_dev, dtype=torch.float32))
                acc[0] = h_i if acc[0] is None else (acc[0] + h_i)

            return hook

        hooks = [model.layers[d - 1].register_forward_hook(make_hook(si)) for si, d in enumerate(depths[:-1])]
        try:
            last = model(input_ids=input_ids, attention_mask=attn_mask, use_cache=False).last_hidden_state
        finally:
            for hk in hooks:
                hk.remove()
        h_last = mix_w[-1] * norms[-1](last.to(head_dev, dtype=torch.float32))
        h = h_last if acc[0] is None else (acc[0] + h_last)
        valid = attn_mask.to(head_dev).bool()
        score = F.linear(h, gate_w).squeeze(-1).masked_fill(~valid, -torch.inf)
        pooled = (h * score.softmax(-1).unsqueeze(-1)).sum(1)
        out = scale_val * F.linear(F.normalize(pooled, dim=-1), cls_w)
        return out.float().cpu().numpy()

    def run_safe(seqs):
        nonlocal ovf_batches
        try:
            out = forward_batch(seqs)
            if not np.isfinite(out).all():
                ovf_batches += 1
                model.to(torch.bfloat16)
                out = forward_batch(seqs)
                model.to(torch.float16)
            return out
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            if len(seqs) <= 1:
                raise
            mid = len(seqs) // 2
            return np.concatenate([run_safe(seqs[:mid]), run_safe(seqs[mid:])], axis=0)

    for start in range(0, len(order), BATCH_SIZE):
        idx = order[start : start + BATCH_SIZE]
        seqs = [encoded[i] for i in idx]
        logits[idx] = run_safe(seqs)

    del model, norms, mix_w, gate_w, cls_w, head_sd
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    assert logits.shape == (len(texts), 18) and np.isfinite(logits).all()
    raw_std = float(logits.std())
    assert raw_std > 0.1, f"Invalid logits std={raw_std}"
    print(
        f"Qwen8B-Depth S2 inference done on {len(texts)} rows in {time.time() - t0:.1f}s "
        f"| ovf_redo={ovf_batches} | raw_std={raw_std:.3f}",
        flush=True,
    )
    return logits, labels


def find_paths(root: Path) -> tuple[Path, Path, Path]:
    adapter_dir = next(p.parent for p in root.rglob("head.pt") if "qwen8b-depth-s2" in str(p).lower())
    base_dir = None
    for cfg in root.rglob("config.json"):
        low = str(cfg).lower()
        if "/qwen-3/" in low and "/8b/" in low and "8b-base" not in low and "embedding" not in low:
            base_dir = cfg.parent
            break
    if base_dir is None:
        for cfg in root.rglob("config.json"):
            if cfg.parent == adapter_dir:
                continue
            data = json.loads(cfg.read_text())
            if data.get("model_type") == "qwen3" and data.get("num_hidden_layers") == 36:
                base_dir = cfg.parent
                break
    assert base_dir is not None, "Could not locate Qwen3-8B base model directory"
    test_csv = next(root.rglob("test.csv"))
    return base_dir, adapter_dir, test_csv


def main():
    root = Path("/kaggle/input")
    base_dir, adapter_dir, test_csv = find_paths(root)
    test = pd.read_csv(test_csv, dtype=str, keep_default_na=False)
    assert test.id.is_unique and len(test) > 0
    logits, labels = predict_qwen8b_depth_logits(test.text.tolist(), base_dir, adapter_dir)
    preds = np.asarray(labels)[logits.argmax(axis=1)]
    sub = pd.DataFrame({"id": test.id, "model": preds})
    sub.to_parquet("submission.parquet", index=False)
    assert pd.read_parquet("submission.parquet").equals(sub)
    print("AB02 Qwen8B-Depth S2 RAW rows:", len(sub), "preview:", preds[:5].tolist(), flush=True)


if __name__ == "__main__":
    main()
