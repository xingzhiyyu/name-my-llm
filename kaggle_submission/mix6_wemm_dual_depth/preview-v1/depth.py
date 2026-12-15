from concurrent.futures import ThreadPoolExecutor
import gc
import json
import math
import os
import time

import numpy as np
from safetensors.torch import load_file
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModel, AutoModelForSequenceClassification, AutoTokenizer, Qwen3Model


def log_softmax_np(z: np.ndarray) -> np.ndarray:
    z = np.asarray(z, dtype=np.float64)
    m = z.max(axis=1, keepdims=True)
    e = np.exp(z - m)
    return (z - m) - np.log(e.sum(axis=1, keepdims=True))


def _merge_lora_inplace(model, sd: dict, scale: float, prefixes: tuple[str, ...], expected_pairs: int, log=print):
    mods = dict(model.named_modules())
    merged = 0
    for k, A in sd.items():
        if ".lora_A." not in k:
            continue
        b_key = k.replace(".lora_A.", ".lora_B.")
        if b_key not in sd:
            raise KeyError(f"Missing lora_B pair for {k}")
        B = sd[b_key]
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
        W = mods[target].weight
        delta = ((B.to(W.device, torch.float32) @ A.to(W.device, torch.float32)) * scale).to(W.dtype)
        W.data.add_(delta)
        merged += 1
    assert merged == expected_pairs, f"Expected {expected_pairs} LoRA pairs merged, got {merged}"
    log(f"  merged {merged} LoRA pairs in-place (scale={scale})")


def _encode_head_tail(texts, tokenizer, max_len=1024, head=768, tail=256):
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


def _pad_batch(seqs, pad_id: int, device):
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
def run_depth(spec, texts, labels, log=print):
    """Qwen3 and Llama-3.1 with per-model LoRA and six-layer gated readout."""
    t0 = time.time()
    base_dir = spec["path"]
    adp_dir = spec["adapter"]
    bs = spec.get("bs", 8)
    temp = float(spec.get("temp", 1.15))
    w = float(spec.get("w", 2.5))

    settings = json.load(open(os.path.join(adp_dir, "settings.json")))
    m_labels = settings["labels"]
    depths = settings["depths"]
    assert set(m_labels) == set(labels), f"Depth label mismatch: {m_labels}"
    perm = [m_labels.index(c) for c in labels]

    acfg = json.load(open(os.path.join(adp_dir, "adapter_config.json")))
    scale = float(acfg["lora_alpha"]) / float(acfg["r"])

    tok = AutoTokenizer.from_pretrained(base_dir, use_fast=True, local_files_only=True)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    pad_id = tok.pad_token_id
    encoded = _encode_head_tail(
        texts,
        tok,
        max_len=int(settings.get("max_length", 1024)),
        head=int(settings.get("max_length", 1024)) - int(settings.get("tail", 256)),
        tail=int(settings.get("tail", 256)),
    )

    llama = spec["type"]=="ours_llama_depth"
    assert depths == ([5,11,16,21,27,32] if llama else [6,12,18,24,30,36])
    model_cls = AutoModel if llama else Qwen3Model
    model = model_cls.from_pretrained(
        base_dir,
        dtype=torch.float16,
        attn_implementation="sdpa",
        use_cache=False,
        device_map="auto",
        local_files_only=True,
    ).eval()
    sd = load_file(os.path.join(adp_dir, "adapter_model.safetensors"))
    _merge_lora_inplace(
        model,
        sd,
        scale,
        prefixes=("base_model.model.", "base_model.model.model.", "model."),
        expected_pairs=224 if llama else 252,
        log=log,
    )
    del sd
    gc.collect()
    torch.cuda.empty_cache()

    head_sd = torch.load(os.path.join(adp_dir, "head.pt"), map_location="cpu", weights_only=True)
    width = int(head_sd["weight"].shape[1])
    head_dev = torch.device("cuda:0")
    norms = nn.ModuleList(nn.LayerNorm(width) for _ in depths)
    for i in range(len(depths)):
        norms[i].load_state_dict({"weight": head_sd[f"norms.{i}.weight"], "bias": head_sd[f"norms.{i}.bias"]})
    norms = norms.to(head_dev, dtype=torch.float32).eval()
    mix_w = head_sd["mix"].to(head_dev, dtype=torch.float32).softmax(0)
    gate_w = head_sd["gate.weight"].to(head_dev, dtype=torch.float32)  # (1, width)
    cls_w = F.normalize(head_sd["weight"].to(head_dev, dtype=torch.float32), dim=-1)  # (18, width)
    scale_val = float(head_sd["log_scale"].float().clamp(0.0, math.log(100.0)).exp().item())

    in_dev = model.embed_tokens.weight.device
    order = np.argsort([len(s) for s in encoded], kind="stable")
    export_features = spec["type"]=="ours_qdepth"
    logits = np.zeros((len(texts), len(m_labels)+(width if export_features else 0)), dtype=np.float32)
    ovf_batches = 0

    def _forward_batch(seqs):
        input_ids, attn_mask = _pad_batch(seqs, pad_id, in_dev)
        acc = [None]

        def _make_hook(slot_idx):
            def _hook(_mod, _inp, output):
                x = output[0] if isinstance(output, tuple) else output
                h_i = mix_w[slot_idx] * norms[slot_idx](x.to(head_dev, dtype=torch.float32))
                acc[0] = h_i if acc[0] is None else (acc[0] + h_i)
            return _hook

        hooks = [model.layers[d - 1].register_forward_hook(_make_hook(si)) for si, d in enumerate(depths[:-1])]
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
        if export_features:
            out=torch.cat([out,F.normalize(pooled,dim=-1)],dim=1)
        return out.float().cpu().numpy()

    def _run_safe(seqs):
        nonlocal ovf_batches
        try:
            out = _forward_batch(seqs)
            if not np.isfinite(out).all():
                ovf_batches += 1
                model.to(torch.bfloat16)
                out = _forward_batch(seqs)
                model.to(torch.float16)
            return out
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            if len(seqs) <= 1:
                raise
            mid = len(seqs) // 2
            return np.concatenate([_run_safe(seqs[:mid]), _run_safe(seqs[mid:])], axis=0)

    for start in range(0, len(order), bs):
        idx = order[start : start + bs]
        seqs = [encoded[i] for i in idx]
        logits[idx] = _run_safe(seqs)

    del model, norms, mix_w, gate_w, cls_w, head_sd
    gc.collect()
    torch.cuda.empty_cache()

    raw = logits[:, perm].astype(np.float64)
    assert np.isfinite(raw).all() and raw.std() > 0.1, f"Invalid depth logits std={raw.std()}"
    if export_features:
        features=logits[:,len(m_labels):].copy()
        assert features.shape==(len(texts),4096) and np.isfinite(features).all()
        assert np.allclose(np.linalg.norm(features,axis=1),1.,atol=.002)
        return raw/temp,features
    return raw/temp
