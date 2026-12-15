"""Offline integration checks for command paths, Linear V2 exactness, ModernBERT thread safety, and 540 val proxy."""
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import sys
import textwrap
import types
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from scipy.special import softmax
from sklearn.feature_extraction.text import TfidfVectorizer
import torch
from transformers import ModernBertConfig, ModernBertForSequenceClassification

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]

cells = ["".join(c["source"]) for c in json.loads((HERE / "qembed_dual_depth.ipynb").read_text())["cells"]]
files = {c.split("\n")[0].split()[-1]: c.split("\n", 1)[1] for c in cells if c.startswith("%%writefile")}

# 1. Verify preview & full rerun command paths and CLI flags.
source = next(c for c in cells if "qe_cmd =" in c)
source = source[: source.index("if status:")]
temp = TemporaryDirectory()
source = source.replace("/kaggle/temp/qembed_preview", temp.name)
for fast in (True, False):
    commands = []
    args = dict.fromkeys(
        (
            "B14 B25_14 AQ14V5 OQ4 N14B Q25_14 OURS_LINEAR OURS_DEB OURS_MBERT B8_INST "
            "OURS_QDEPTH BL OURS_LLAMA QEMBED_BASE OURS_QEMBED DATA QEMBED_CACHE FINAL_LOGITS "
            "PREFIT GSQ_ASSETS"
        ).split(),
        "example_path",
    )
    config = dict(keep=27, layers=[2], max_len=384, eos_id=12)
    args.update(
        FAST_COMMIT=fast,
        N14BC=config,
        Q25_14C=config,
        NB_T0=0,
        RUN_LIMIT_S=25200,
        MIX_FROM=10,
        sys=sys,
        os=os,
        json=json,
        KaggleInputs=types.SimpleNamespace(check=lambda: None),
        run=lambda cmd, env: commands.append(cmd),
        pd=pd,
        Path=Path,
        DATA=str(ROOT / "artifacts" / "qlora_data"),
    )
    exec(source, args)
    qe, base = commands
    assert ("--preview" in qe) == ("--preview" in base) == fast
    assert ("--gsq_dir" in base) == (not fast) and "--prefit_core" in base
    path = base[base.index("--data") + 1]
    assert path == qe[qe.index("--data") + 1]
    if fast:
        demo = pd.read_csv(Path(path) / "test.csv")
        reference = pd.read_csv(Path(path) / "train.csv")
        assert len(demo) == 128 and demo.id.is_unique and len(reference) == 384
        assert demo.id.tolist()[:3] == pd.read_csv(Path(args["DATA"]) / "test.csv").id.tolist()
    else:
        assert path == args["DATA"]
    assert qe[qe.index("--out") + 1] == base[base.index("--qembed_cache") + 1]
    assert len(json.loads(base[base.index("--models") + 1])) == 8
    for flag in base:
        if flag.startswith("--"):
            assert f'p.add_argument("{flag}"' in files["infer.py"], flag
    for flag in qe:
        if flag.startswith("--") and flag not in ("--base", "--adapter", "--data", "--out"):
            assert f'p.add_argument("{flag}"' in files["qwen_embed_worker.py"], flag
temp.cleanup()
print("Preview and full commands OK")

# 2. Verify ModernBERT dual-thread inference_mode safety on CPU.
@torch.inference_mode()
def check_mbert_threads(src, n):
    begin = src.index("    def _worker(slot):")
    prefix = "    @torch.inference_mode()\n"
    assert src[:begin].endswith(prefix)
    begin -= len(prefix)
    body = textwrap.dedent(src[begin : src.index("    del models", begin)])
    cfg = ModernBertConfig(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        pad_token_id=0,
        sep_token_id=2,
        bos_token_id=1,
        eos_token_id=2,
        cls_token_id=1,
        num_labels=18,
        local_attention=8,
        max_position_embeddings=64,
        reference_compile=False,
        attn_implementation="eager",
    )
    models = [ModernBertForSequenceClassification(cfg).eval() for _ in range(2)]
    result = np.full((n, 18), np.nan)
    env = dict(
        torch=torch,
        models=models,
        logits=result,
        log=lambda *a: None,
        pad_id=0,
        _pad_batch=lambda seqs, pad_id, dev: (torch.tensor(seqs), torch.ones(len(seqs), len(seqs[0]), dtype=torch.long)),
        use_gpus=[0, 1] if n >= 64 else [0],
        ThreadPoolExecutor=ThreadPoolExecutor,
        encoded=[[1, 4, 5, 2]] * n,
        batches=[np.arange(i, min(n, i + 16)) for i in range(0, n, 16)],
    )
    exec(body, env)
    assert np.isfinite(result).all()


torch.manual_seed(0)
torch.set_num_threads(1)
for size in (3, 64, 128):
    check_mbert_threads(files["ours_runners.py"], size)
print("ModernBERT thread safety OK")

# 3. Verify swap_votes.py Linear V2 exactness and QEmbed + Dual Depth + ModernBERT + Linear V2 540 val proxy.
runner = files["ours_runners.py"]
cpu = (
    """import time, numpy as np
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize
"""
    + runner[runner.index("TAU_SIM =") : runner.index("def _merge_lora_inplace")]
)
for name, code in [
    ("ours_runners", cpu),
    ("prompt_groups", files["prompt_groups.py"]),
    ("swap_votes", files["swap_votes.py"]),
]:
    mod = types.ModuleType(name)
    sys.modules[name] = mod
    exec(code, mod.__dict__)

from ours_runners import build_simknn_graph, center_self_included, log_softmax_np
from prompt_groups import capped_agglo
from swap_votes import mix_qembed, predict_linear_v2, run_linear_v2

art = ROOT / "artifacts"
val = pd.read_parquet(art / "modernbert_large/official_val_540.parquet")
texts = val.text.tolist()
labels = sorted(val.model.unique())
y = np.array([labels.index(m) for m in val.model])

# Exactness check for Linear V2 portable inference
z_lv2, lv2_cls = predict_linear_v2(texts, ROOT / "linear_v2/weights")
ev = np.load(art / "linear_v2/eval.npz", allow_pickle=False)
assert lv2_cls == ev["labels"].astype(str).tolist()
max_err = float(np.abs(z_lv2 - ev["v2_200_simknn"]).max())
print(f"Linear V2 max abs error vs eval.npz: {max_err:.2e}")
assert max_err < 1e-5, max_err

# 540 val holdout proxy with exact infer.py blend + mix_qembed + Sinkhorn
graph = build_simknn_graph(texts, log=lambda *a: None)


def load_aligned(path, key="logits", cls_key="classes"):
    z = np.load(path, allow_pickle=False)
    df = pd.DataFrame(z[key], index=z["ids"].astype(str), columns=z[cls_key].astype(str))
    return df.loc[val.id.astype(str), labels].to_numpy(dtype=np.float64)


qd = load_aligned(art / "qwen8b_depth/s2_00135.npz")
ld = load_aligned(art / "llama8b_depth/s2_00270.npz")
mb = load_aligned(art / "modernbert_large/runs/20261212_mbert_large_200k/stage2/best/val_logits.npz")
qe_npz = np.load(art / "qwen8b_embed_depth/s2_00060.npz", allow_pickle=False)
qe_ord = [qe_npz["classes"].astype(str).tolist().index(l) for l in labels]
qe_p = load_aligned(art / "qwen8b_embed_depth/s2_00060.npz", "logits")
qe_c = load_aligned(art / "qwen8b_embed_depth/s2_00060.npz", "centered_logits")
qe_b = qe_npz["centered_bias"][qe_ord].astype(np.float64)

lp_terms = {
    "qd": 2.5 * log_softmax_np(center_self_included(qd / 1.15, graph)),
    "ld": 2.5 * log_softmax_np(center_self_included(ld / 1.0, graph)),
    "mb": 1.5 * log_softmax_np(center_self_included(mb / 3.67, graph)),
    "l2": run_linear_v2(dict(ckpt=ROOT / "linear_v2/weights", w=0.25, scale=2.434), texts, labels, graph, log=lambda *a: None),
}
lpn = sum(lp_terms.values()) / len(lp_terms)
P0 = softmax(lpn, axis=1)

Xc = TfidfVectorizer(sublinear_tf=True, stop_words="english", min_df=2, max_df=0.05).fit_transform(texts)
G_tfidf = capped_agglo((Xc @ Xc.T).toarray(), 18, 0.15)
P = mix_qembed(P0, qe_p, qe_c, qe_b, np.ones(len(y), dtype=bool), G_tfidf, 0.40, print)

Q = P.copy()
marg = np.clip(P.mean(0), 1e-6, None)
marg /= marg.sum()
target = np.clip(0.65 * marg + 0.35 * (np.ones(18) / 18.0), 1e-6, None)
target /= target.sum()
for _ in range(100):
    Q *= (len(Q) * target[None, :]) / np.clip(Q.sum(0, keepdims=True), 1e-12, None)
    Q /= np.clip(Q.sum(1, keepdims=True), 1e-12, None)
final_p = softmax(0.70 * np.log(P + 1e-12) + 0.30 * np.log(Q + 1e-12), axis=1)
acc = int((final_p.argmax(1) == y).sum())
print(f"5-model proxy (TF-IDF groups + Sinkhorn): {acc}/540 ({acc / 540:.4f})")
assert acc >= 388, acc
print("ALL LOCAL CHECKS PASSED")
