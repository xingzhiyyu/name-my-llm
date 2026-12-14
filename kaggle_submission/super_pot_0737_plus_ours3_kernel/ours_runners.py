"""Standalone fp16/fp32 inference runners for our 3 orthogonal models:
  1) ours_mbert      : ModernBERT-large 395M S2E6 (bidirectional encoder, 50k BPE, FP32 SDPA)
  2) ours_qdepth     : Qwen8B-Depth S2 (Qwen3-8B instruct, 6-layer gated depth pooling + cosine head)
  3) ours_llama_mean : Llama-3.1-8B Mean S6750 (masked mean pooling, reuses /tmp/llama-3.1/8b)

Zero peft / zero bitsandbytes dependencies: LoRA weights are merged directly in PyTorch.
"""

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


TAU_SIM = 0.175
TOP_K = 20
ALPHA_MAX = 1.0
SHRINK_M0 = 2.0
SIM_BLOCK_SIZE = 512


def log_softmax_np(z: np.ndarray) -> np.ndarray:
    z = np.asarray(z, dtype=np.float64)
    m = z.max(axis=1, keepdims=True)
    e = np.exp(z - m)
    return (z - m) - np.log(e.sum(axis=1, keepdims=True))


def build_simknn_graph(texts, log=print):
    """Pure-text N-invariant TF-IDF similarity graph for T1-v2 self-included centering."""
    n = len(texts)
    if n < 20:
        empty = sparse.csr_matrix((n, n), dtype=np.float32)
        z = np.zeros(n, dtype=np.float64)
        return empty, z, z, z
    t0 = time.time()
    vw = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=2, max_features=80000)
    vc = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True, min_df=2, max_features=80000)
    X = sparse.hstack([vw.fit_transform(texts), vc.fit_transform(texts)], format="csr")
    X = normalize(X, norm="l2", axis=1).astype(np.float32)

    rows_l, cols_l, vals_l = [], [], []
    for start in range(0, n, SIM_BLOCK_SIZE):
        end = min(start + SIM_BLOCK_SIZE, n)
        sim = (X[start:end] @ X.T).toarray()
        for r_off in range(end - start):
            i = start + r_off
            row = sim[r_off]
            row[i] = -1.0
            cand = np.flatnonzero(row >= TAU_SIM)
            if cand.size == 0:
                continue
            if cand.size > TOP_K:
                top_idx = np.argpartition(row[cand], -TOP_K)[-TOP_K:]
                cand = cand[top_idx]
            rows_l.append(np.full(cand.size, i, dtype=np.int32))
            cols_l.append(cand.astype(np.int32))
            vals_l.append(row[cand].astype(np.float32))
    if not rows_l:
        W = sparse.csr_matrix((n, n), dtype=np.float32)
    else:
        W = sparse.csr_matrix(
            (np.concatenate(vals_l), (np.concatenate(rows_l), np.concatenate(cols_l))),
            shape=(n, n),
            dtype=np.float32,
        )
    w_sum = np.asarray(W.sum(axis=1)).ravel().astype(np.float64)
    w_sq = np.asarray(W.multiply(W).sum(axis=1)).ravel().astype(np.float64)
    n_eff = np.where(w_sq > 0, (w_sum ** 2) / np.maximum(w_sq, 1e-12), 0.0)
    alpha = ALPHA_MAX * (n_eff / (n_eff + SHRINK_M0))
    log(
        f"ours simknn graph: n={n}, nnz={W.nnz}, rows_w_nb={int((n_eff > 0).sum())}, "
        f"mean_alpha={float(alpha.mean()):.3f} ({time.time() - t0:.1f}s)"
    )
    return W, alpha, w_sum, n_eff


def center_self_included(z: np.ndarray, sim_graph) -> np.ndarray:
    W, alpha, w_sum, n_eff = sim_graph
    z = np.asarray(z, dtype=np.float64)
    if W.nnz == 0:
        return z
    w_self = np.where(n_eff > 0, w_sum / np.maximum(n_eff, 1e-12), 1.0)
    denom = w_sum + w_self
    nb_sum = W @ z + w_self[:, None] * z
    mean_nb = nb_sum / np.maximum(denom[:, None], 1e-12)
    return z - alpha[:, None] * mean_nb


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
def run_ours_mbert(spec, texts, labels, sim_graph, log=print):
    """FP32 SDPA ModernBERT-large 395M S2E6 (uses 2xT4 data-parallel when n >= 64)."""
    t0 = time.time()
    model_dir = spec["ckpt"]
    bs = spec.get("bs", 16)
    max_len = spec.get("max_len", 512)
    temp = float(spec.get("temp", 3.67))
    w = float(spec.get("w", 1.5))

    tok = AutoTokenizer.from_pretrained(model_dir, use_fast=True, local_files_only=True)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    pad_id = tok.pad_token_id

    labels_path = os.path.join(model_dir, "labels.json")
    if os.path.isfile(labels_path):
        m_labels = json.load(open(labels_path))
    else:
        cfg = json.load(open(os.path.join(model_dir, "config.json")))
        m_labels = [cfg["id2label"][str(i)] for i in range(len(cfg["id2label"]))]
    assert set(m_labels) == set(labels), f"ModernBERT label mismatch: {m_labels}"
    perm = [m_labels.index(c) for c in labels]

    encoded = tok(
        list(texts),
        truncation=True,
        max_length=max_len,
        padding=False,
        return_attention_mask=False,
        return_token_type_ids=False,
    )["input_ids"]
    order = np.argsort([len(s) for s in encoded], kind="stable")
    batches = [order[s : s + bs] for s in range(0, len(order), bs)]

    n_gpus = torch.cuda.device_count()
    use_gpus = [0, 1] if (n_gpus >= 2 and len(texts) >= 64) else [0]
    models = []
    for g in use_gpus:
        m = AutoModelForSequenceClassification.from_pretrained(
            model_dir,
            dtype=torch.float32,
            attn_implementation="sdpa",
            local_files_only=True,
        ).to(f"cuda:{g}").eval()
        models.append(m)
    log(f"ours_mbert loaded on gpus={use_gpus} (dtype=fp32, bs={bs}, n={len(texts)})")

    logits = np.zeros((len(texts), len(m_labels)), dtype=np.float32)

    def _worker(slot):
        dev = f"cuda:{use_gpus[slot]}"
        m = models[slot]
        for idx in batches[slot :: len(use_gpus)]:
            seqs = [encoded[i] for i in idx]
            input_ids, attn_mask = _pad_batch(seqs, pad_id, dev)
            out = m(input_ids=input_ids, attention_mask=attn_mask).logits
            logits[idx] = out.float().cpu().numpy()

    if len(use_gpus) == 1:
        _worker(0)
    else:
        with ThreadPoolExecutor(len(use_gpus)) as ex:
            for fut in [ex.submit(_worker, s) for s in range(len(use_gpus))]:
                fut.result()

    del models
    gc.collect()
    torch.cuda.empty_cache()

    raw = logits[:, perm].astype(np.float64)
    assert np.isfinite(raw).all() and raw.std() > 0.1, f"Invalid ours_mbert logits std={raw.std()}"
    centered = center_self_included(raw / temp, sim_graph)
    lp = log_softmax_np(centered)
    log(f"ours_mbert done in {time.time() - t0:.1f}s | raw_std={raw.std():.3f} | w={w}")
    return lp * w


@torch.inference_mode()
def run_ours_qdepth(spec, texts, labels, sim_graph, log=print):
    """Qwen8B-Depth S2: Qwen3-8B instruct + 252 LoRA pairs merged in-place + 6-layer gated depth Readout."""
    t0 = time.time()
    base_dir = spec["path"]
    adp_dir = spec["adapter"]
    bs = spec.get("bs", 8)
    temp = float(spec.get("temp", 1.15))
    w = float(spec.get("w", 2.5))

    settings = json.load(open(os.path.join(adp_dir, "settings.json")))
    m_labels = settings["labels"]
    depths = settings["depths"]
    assert set(m_labels) == set(labels), f"Qwen8B-Depth label mismatch: {m_labels}"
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

    model = Qwen3Model.from_pretrained(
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
        expected_pairs=252,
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
    logits = np.zeros((len(texts), len(m_labels)), dtype=np.float32)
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
    assert np.isfinite(raw).all() and raw.std() > 0.1, f"Invalid ours_qdepth logits std={raw.std()}"
    centered = center_self_included(raw / temp, sim_graph)
    lp = log_softmax_np(centered)
    log(f"ours_qdepth done in {time.time() - t0:.1f}s | ovf_redo={ovf_batches} | raw_std={raw.std():.3f} | w={w}")
    return lp * w


@torch.inference_mode()
def run_ours_llama_mean(spec, texts, labels, sim_graph, log=print):
    """Llama-3.1-8B Mean S6750: reuses /tmp/llama-3.1/8b + 224 LoRA pairs merged in-place + masked mean."""
    t0 = time.time()
    base_dir = spec["path"]
    adp_dir = spec["adapter"]
    bs = spec.get("bs", 8)
    temp = float(spec.get("temp", 1.034))
    w = float(spec.get("w", 1.5))

    m_labels = json.load(open(os.path.join(adp_dir, "labels.json")))
    assert set(m_labels) == set(labels), f"Llama-S6750 label mismatch: {m_labels}"
    perm = [m_labels.index(c) for c in labels]

    acfg = json.load(open(os.path.join(adp_dir, "adapter_config.json")))
    scale = float(acfg["lora_alpha"]) / float(acfg["r"])

    tok = AutoTokenizer.from_pretrained(base_dir, use_fast=True, local_files_only=True)
    tok.pad_token = tok.eos_token
    pad_id = tok.pad_token_id
    encoded = _encode_head_tail(texts, tok, max_len=1024, head=768, tail=256)

    model = AutoModel.from_pretrained(
        base_dir,
        dtype=torch.float16,
        attn_implementation="sdpa",
        use_cache=False,
        device_map="auto",
        local_files_only=True,
    ).eval()
    sd = load_file(os.path.join(adp_dir, "adapter_model.safetensors"))
    score_w = sd["base_model.model.score.weight"].float().cpu().numpy()  # (18, 4096)
    assert score_w.shape[0] == 18 and np.isfinite(score_w).all()
    _merge_lora_inplace(
        model,
        sd,
        scale,
        prefixes=("base_model.model.model.", "base_model.model.", "model."),
        expected_pairs=224,
        log=log,
    )
    del sd
    gc.collect()
    torch.cuda.empty_cache()

    in_dev = model.embed_tokens.weight.device
    order = np.argsort([len(s) for s in encoded], kind="stable")
    logits = np.zeros((len(texts), len(m_labels)), dtype=np.float32)
    ovf_batches = 0

    def _forward_batch(seqs):
        input_ids, attn_mask = _pad_batch(seqs, pad_id, in_dev)
        hidden = model(input_ids=input_ids, attention_mask=attn_mask, use_cache=False).last_hidden_state
        mask = attn_mask.to(hidden.device).unsqueeze(-1).bool()
        summed = hidden.masked_fill(~mask, 0).sum(dim=1, dtype=torch.float32)
        count = mask.sum(dim=1).clamp_min(1)
        pooled = (summed / count).cpu().numpy()
        return pooled @ score_w.T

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

    del model, score_w
    gc.collect()
    torch.cuda.empty_cache()

    raw = logits[:, perm].astype(np.float64)
    assert np.isfinite(raw).all() and raw.std() > 0.1, f"Invalid ours_llama_mean logits std={raw.std()}"
    centered = center_self_included(raw / temp, sim_graph)
    lp = log_softmax_np(centered)
    log(f"ours_llama_mean done in {time.time() - t0:.1f}s | ovf_redo={ovf_batches} | raw_std={raw.std():.3f} | w={w}")
    return lp * w
