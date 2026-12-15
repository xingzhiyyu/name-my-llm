"""Frozen Qwen3-Embedding-8B text grouping, then in-place LoRA merge for 8-depth dual-head scoring."""
import argparse
import gc
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
from safetensors import safe_open
import torch
from torch import nn
import torch.nn.functional as F
from transformers import AutoTokenizer, Qwen3Model

INSTRUCTION = "Instruct: Identify the language model that generated the text based on its writing style.\nQuery: "
DEPTHS = (3, 6, 9, 12, 18, 24, 30, 36)
TARGET_MODULES = {"q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"}
MAX_LENGTH = 512
TERMINAL = 151643


@torch.inference_mode()
def encode_frozen_groups(model, tok, texts, eos, pad, max_len=512, tok_budget=8192):
    first_dev = next(model.parameters()).device
    ids = []
    for t in texts:
        x = tok(t, truncation=True, max_length=max_len - 1)["input_ids"]
        ids.append(x if x and x[-1] == eos else x + [eos])
    order = np.argsort([len(x) for x in ids], kind="stable")
    emb = np.zeros((len(texts), model.config.hidden_size), dtype=np.float16)
    budget, done, ooms = tok_budget, 0, 0
    while done < len(order):
        end = done + 1
        while end < len(order) and (end - done + 1) * len(ids[order[end]]) <= budget:
            end += 1
        idx = order[done:end]
        try:
            width = max(len(ids[i]) for i in idx)
            inp = torch.full((len(idx), width), pad, dtype=torch.long)
            att = torch.zeros((len(idx), width), dtype=torch.long)
            for r, i in enumerate(idx):
                inp[r, : len(ids[i])] = torch.tensor(ids[i], dtype=torch.long)
                att[r, : len(ids[i])] = 1
            hidden = model(
                input_ids=inp.to(first_dev),
                attention_mask=att.to(first_dev),
                use_cache=False,
            ).last_hidden_state
            vec = hidden[
                torch.arange(len(idx), device=hidden.device),
                (att.sum(1) - 1).to(hidden.device),
            ].float()
            emb[idx] = F.normalize(vec, dim=-1).cpu().numpy().astype(np.float16)
            del hidden, vec, inp, att
            done = end
        except torch.cuda.OutOfMemoryError:
            if len(idx) == 1:
                raise
            torch.cuda.empty_cache()
            ooms += 1
            budget = max(len(ids[order[done]]), budget // 2)
            print(f"qembed_groups: OOM, token budget -> {budget}", flush=True)
    assert np.isfinite(emb).all(), "Non-finite frozen grouping embeddings"
    norms = np.linalg.norm(emb.astype(np.float32), axis=1)
    assert np.allclose(norms, 1.0, atol=2e-3), (float(norms.min()), float(norms.max()))
    return emb, ooms


def merge_lora_inplace(model, adapter_dir: Path):
    cfg = json.loads((adapter_dir / "adapter_config.json").read_text())
    r = int(cfg["r"])
    alpha = float(cfg["lora_alpha"])
    scale = alpha / r
    assert r == 16 and abs(scale - 2.0) < 1e-6, (r, alpha)

    pairs = {}
    with safe_open(str(adapter_dir / "adapter_model.safetensors"), framework="pt", device="cpu") as sf:
        for k in sf.keys():
            if k.endswith(".lora_A.weight"):
                stem = k[: -len(".lora_A.weight")]
                pairs.setdefault(stem, {})["A"] = sf.get_tensor(k)
            elif k.endswith(".lora_B.weight"):
                stem = k[: -len(".lora_B.weight")]
                pairs.setdefault(stem, {})["B"] = sf.get_tensor(k)
            else:
                raise ValueError(f"Unexpected LoRA key: {k}")

    assert len(pairs) == 252, f"Expected 252 LoRA pairs, got {len(pairs)}"
    merged = 0
    with torch.no_grad():
        for stem, ab in pairs.items():
            assert "A" in ab and "B" in ab, stem
            mod_name = stem
            for prefix in ("base_model.model.model.", "base_model.model."):
                if mod_name.startswith(prefix):
                    mod_name = mod_name[len(prefix) :]
                    break
            assert mod_name.rsplit(".", 1)[-1] in TARGET_MODULES, mod_name
            mod = model.get_submodule(mod_name)
            assert isinstance(mod, nn.Linear), mod_name
            w = mod.weight
            dev = w.device
            delta = (ab["B"].to(dev, dtype=torch.float32) @ ab["A"].to(dev, dtype=torch.float32)) * scale
            assert delta.shape == w.shape, (mod_name, delta.shape, w.shape)
            w.data.copy_((w.data.float() + delta).to(w.dtype))
            del delta
            merged += 1
    assert merged == 252, merged
    del pairs
    gc.collect()
    torch.cuda.empty_cache()
    return merged, scale


@torch.inference_mode()
def score_multidepth(model, tok, texts, adapter_dir: Path, pad_id: int, batch_size: int = 4):
    hidden_size = int(model.config.hidden_size)
    head_dev = "cuda:0"
    norms = nn.ModuleList([nn.LayerNorm(hidden_size, device=head_dev, dtype=torch.float32) for _ in DEPTHS])
    plain_head = nn.Linear(hidden_size * len(DEPTHS), 18, device=head_dev, dtype=torch.float32)
    cent_head = nn.Linear(hidden_size * len(DEPTHS), 18, device=head_dev, dtype=torch.float32)
    state = torch.load(adapter_dir / "head.pt", map_location="cpu", weights_only=True)
    for idx in range(len(DEPTHS)):
        norms[idx].weight.copy_(state[f"norms.{idx}.weight"].float().to(head_dev))
        norms[idx].bias.copy_(state[f"norms.{idx}.bias"].float().to(head_dev))
    plain_head.weight.copy_(state["plain.weight"].float().to(head_dev))
    plain_head.bias.copy_(state["plain.bias"].float().to(head_dev))
    cent_head.weight.copy_(state["centered.weight"].float().to(head_dev))
    cent_head.bias.copy_(state["centered.bias"].float().to(head_dev))
    del state
    for m in (norms, plain_head, cent_head):
        m.requires_grad_(False).eval()

    seqs = []
    for i in range(0, len(texts), 512):
        part = [INSTRUCTION + t for t in texts[i : i + 512]]
        batch = tok(
            part,
            truncation=True,
            max_length=MAX_LENGTH,
            add_special_tokens=True,
            return_attention_mask=False,
        )["input_ids"]
        for ids in batch:
            assert ids
            if ids[-1] != pad_id:
                ids = ids[: MAX_LENGTH - 1] + [pad_id]
            assert len(ids) <= MAX_LENGTH and ids[-1] == pad_id
            seqs.append(ids)

    order = sorted(range(len(seqs)), key=lambda i: len(seqs[i]))
    n = len(texts)
    plain_out = np.zeros((n, 18), dtype=np.float32)
    cent_out = np.zeros((n, 18), dtype=np.float32)
    finite = np.ones(n, dtype=bool)
    first_dev = next(model.parameters()).device

    def run_batch(idx_list):
        width = (max(len(seqs[i]) for i in idx_list) + 7) // 8 * 8
        inp = torch.full((len(idx_list), width), pad_id, dtype=torch.long)
        att = torch.zeros((len(idx_list), width), dtype=torch.long)
        for r, i in enumerate(idx_list):
            s = seqs[i]
            inp[r, : len(s)] = torch.tensor(s, dtype=torch.long)
            att[r, : len(s)] = 1
        last_pos = att.sum(1) - 1
        row_idx = torch.arange(len(idx_list))
        captured = []

        def hook(_mod, _args, output):
            x = output[0] if isinstance(output, tuple) else output
            captured.append(x[row_idx.to(x.device), last_pos.to(x.device)].float().to(head_dev))

        hooks = [model.layers[d - 1].register_forward_hook(hook) for d in DEPTHS[:-1]]
        try:
            final_h = model(
                input_ids=inp.to(first_dev),
                attention_mask=att.to(first_dev),
                use_cache=False,
            ).last_hidden_state
            last_vec = final_h[row_idx.to(final_h.device), last_pos.to(final_h.device)].float().to(head_dev)
            captured.append(F.normalize(last_vec, dim=-1))
        finally:
            for h in hooks:
                h.remove()
        assert len(captured) == len(DEPTHS)
        fused = torch.cat([norm(v) for norm, v in zip(norms, captured)], dim=-1)
        p_z = plain_head(fused).float().cpu().numpy()
        c_z = cent_head(fused).float().cpu().numpy()
        del fused, captured, inp, att, final_h
        return p_z, c_z

    for s in range(0, len(order), batch_size):
        idx = order[s : s + batch_size]
        try:
            p_z, c_z = run_batch(idx)
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            ps, cs = [], []
            for i in idx:
                pi, ci = run_batch([i])
                ps.append(pi)
                cs.append(ci)
            p_z, c_z = np.concatenate(ps, axis=0), np.concatenate(cs, axis=0)
        ok = np.isfinite(p_z).all(1) & np.isfinite(c_z).all(1)
        if not ok.all():
            for row_i, good in zip(idx, ok):
                if not good:
                    finite[row_i] = False
            p_z = np.nan_to_num(p_z)
            c_z = np.nan_to_num(c_z)
        plain_out[idx] = p_z
        cent_out[idx] = c_z

    cbias = cent_head.bias.detach().float().cpu().numpy().astype(np.float64)
    return plain_out, cent_out, cbias, finite


def main():
    p = argparse.ArgumentParser()
    for key in ("base", "adapter", "data", "out"):
        p.add_argument("--" + key, required=True, type=Path)
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--preview", action="store_true")
    args = p.parse_args()

    t0 = time.monotonic()
    torch.set_num_threads(2)
    for key in (
        "allow_tf32",
        "allow_fp16_reduced_precision_reduction",
        "allow_bf16_reduced_precision_reduction",
    ):
        setattr(torch.backends.cuda.matmul, key, False)
    torch.backends.cudnn.allow_tf32 = False

    cfg = json.loads((args.adapter / "settings.json").read_text())
    assert cfg["base"] == "Qwen/Qwen3-Embedding-8B" and len(set(cfg["labels"])) == 18
    assert tuple(cfg["depths"]) == DEPTHS, cfg["depths"]

    test = pd.read_csv(args.data / "test.csv", dtype={"id": str})
    train = pd.read_csv(args.data / "train.csv", usecols=["text"])
    test_texts = test.text.fillna("").astype(str).tolist()
    train_texts = train.text.fillna("").astype(str).tolist()

    tok = AutoTokenizer.from_pretrained(args.base, local_files_only=True)
    tok.padding_side = "right"
    assert tok.decode([TERMINAL]) == "<|endoftext|>", tok.decode([TERMINAL])
    eos = TERMINAL
    pad = TERMINAL

    gpus = torch.cuda.device_count()
    assert gpus >= 1
    model_cfg = json.loads((args.base / "config.json").read_text())
    n_layers = int(model_cfg["num_hidden_layers"])
    assert n_layers == 36, n_layers
    place = {"embed_tokens": 0, "norm": gpus - 1, "rotary_emb": gpus - 1}
    cut = 16 if gpus >= 2 else n_layers
    place.update({f"layers.{i}": 0 if i < cut else 1 for i in range(n_layers)})

    print(
        "QEmbed GPU",
        torch.cuda.get_device_name(0),
        "gpus",
        gpus,
        "test",
        len(test_texts),
        "train",
        len(train_texts),
        flush=True,
    )
    model = Qwen3Model.from_pretrained(
        args.base,
        local_files_only=True,
        dtype=torch.float16,
        device_map=place,
        attn_implementation="sdpa",
        use_cache=False,
    ).eval()
    model.requires_grad_(False)

    t_grp = time.monotonic()
    emb_all, ooms = encode_frozen_groups(model, tok, test_texts + train_texts, eos, pad)
    query_emb = emb_all[: len(test_texts)]
    ref_emb = emb_all[len(test_texts) :]
    print(
        "QEMBED_FROZEN_EMB_OK",
        query_emb.shape,
        ref_emb.shape,
        "ooms",
        ooms,
        "seconds",
        round(time.monotonic() - t_grp, 1),
        flush=True,
    )

    merged, scale = merge_lora_inplace(model, args.adapter)
    print(f"QEMBED_LORA_MERGED pairs={merged} scale={scale}", flush=True)

    t_sc = time.monotonic()
    plain, centered, cbias, finite = score_multidepth(
        model, tok, test_texts, args.adapter, pad_id=pad, batch_size=args.batch
    )
    assert plain.shape == (len(test_texts), 18) and centered.shape == (len(test_texts), 18)
    assert np.isfinite(plain).all() and np.isfinite(centered).all() and np.isfinite(cbias).all()
    assert finite.mean() > 0.95, f"Too many non-finite rows: {(~finite).sum()}/{len(finite)}"
    assert plain.std() > 0.1 and centered.std() > 0.1

    tmp = str(args.out) + ".tmp.npz"
    np.savez(
        tmp,
        ids=test.id.to_numpy(dtype=str),
        labels=np.asarray(cfg["labels"]),
        plain=plain,
        centered=centered,
        centered_bias=cbias,
        finite=finite,
        query=query_emb,
        reference=ref_emb,
    )
    Path(tmp).replace(args.out)
    print(
        "QEMBED_WORKER_OK",
        plain.shape,
        "nonfinite",
        int((~finite).sum()),
        "score_s",
        round(time.monotonic() - t_sc, 1),
        "total_s",
        round(time.monotonic() - t0, 1),
        flush=True,
    )


if __name__ == "__main__":
    main()
