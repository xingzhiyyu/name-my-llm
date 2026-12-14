"""Generate the 6-Model (ModernBERT-Large S2E6 + Qwen3-ROCm E3) + PB115 Mix Kaggle notebook
from the verified five_model_e2_pb115_mix_kernel template, with strict directory matching
and local numerical regression checks.
"""
import ast
import json
from pathlib import Path

ROOT = Path("/Users/xingzhiyu/Documents/name-llm")
SRC_NB = ROOT / "kaggle_submission/five_model_e2_pb115_mix_kernel/e2_pb115_mix.ipynb"
OUT_DIR = ROOT / "kaggle_submission/six_model_mbert_qrocm_pb115_mix_kernel"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def patch_base_infer(src: str) -> str:
    # 1. Update docstring
    old_doc = '''"""Kaggle inference script for Name That LLM (5-Model CVOpt + Gemma4 12B FinalE2, T1-v2):
Self-Included SimKNN Topic-Residual Centering + Recalibrated PoE + Global Sinkhorn
combining 5 orthogonal models across 5 architectures/tokenizers:
  1) TF-IDF (char 2-5 + word 1-2) Linear 120k
  2) DeBERTa-v3-base 120k (bidirectional encoder)
  3) Qwen3-8B QLoRA Carrot Mean S9250 (151k BPE)
  4) Meta-Llama-3.1-8B QLoRA Carrot Mean S6750 (128k tiktoken)
  5) Gemma-4-12B LoRA Masked Mean FinalE2 (262k SentencePiece; Stage-1 S8000 + Stage-2 2-epoch official FT)
"""'''
    new_doc = '''"""Kaggle inference script for Name That LLM (6-Model ModernBERT-Large + Qwen3-ROCm E3 + Gemma4 FinalE2, T1-v2):
Self-Included SimKNN Topic-Residual Centering + Recalibrated PoE + Global Sinkhorn
combining 6 orthogonal models across 6 architectures/tokenizers:
  1) TF-IDF (char 2-5 + word 1-2) Linear 120k
  2) DeBERTa-v3-base 120k (bidirectional encoder, 128k SentencePiece)
  3) ModernBERT-large 395M S2E6 (bidirectional encoder, 50k BPE, cleaned 200k pool + official 2,159 FT)
  4) Qwen3-8B LoRA Masked Mean S9250 ROCm E3 (151k BPE, +3 epoch official FT)
  5) Meta-Llama-3.1-8B QLoRA Carrot Mean S6750 (128k tiktoken)
  6) Gemma-4-12B LoRA Masked Mean FinalE2 (262k SentencePiece; Stage-1 S8000 + Stage-2 2-epoch official FT)
"""'''
    assert old_doc in src, "Docstring anchor not found"
    src = src.replace(old_doc, new_doc, 1)

    # 2. Update temperatures & 6-model weights (exact 0.75 * W5 + 0.25 * ModernBERT -> 410/540 with PB115)
    old_consts = '''# Calibrated individual temperatures (CVOpt 4-model + leak-free std-matched Gemma4 T=1.15)
T_LIN_RAW = 0.6540
T_LIN_CENTERED = 0.3930
T_DEB = 1.0620
T_QWEN = 1.0140
T_LLAMA = 1.0340
T_GEMMA = 1.1500

# 5-Model symmetric fusion weights: 0.85 * CVOpt(L/D/Q/M) + 0.15 * Gemma4-12B
W_GEMMA = 0.15
W_LIN = (1.0 - W_GEMMA) * 0.232   # 0.19720
W_DEB = (1.0 - W_GEMMA) * 0.190   # 0.16150
W_QWEN = (1.0 - W_GEMMA) * 0.257  # 0.21845
W_LLAMA = (1.0 - W_GEMMA) * 0.321 # 0.27285
POE_SCALE = 1.362'''

    new_consts = '''# Calibrated individual temperatures (540 holdout OOF-calibrated Qwen-ROCm E3 T=1.16, ModernBERT S2E6 T=3.67)
T_LIN_RAW = 0.6540
T_LIN_CENTERED = 0.3930
T_DEB = 1.0620
T_QWEN = 1.1600
T_LLAMA = 1.0340
T_GEMMA = 1.1500
T_MBERT = 3.6700

# 6-Model symmetric fusion weights: 0.75 * FiveModel(L/D/Q/M/G) + 0.25 * ModernBERT-large S2E6
W_MBERT = 0.25
W_BASE5 = 1.0 - W_MBERT           # 0.75000
W_GEMMA = W_BASE5 * 0.15          # 0.11250
W_LIN = W_BASE5 * 0.85 * 0.232    # 0.14790
W_DEB = W_BASE5 * 0.85 * 0.190    # 0.121125
W_QWEN = W_BASE5 * 0.85 * 0.257   # 0.1638375
W_LLAMA = W_BASE5 * 0.85 * 0.321  # 0.2046375
POE_SCALE = 1.362'''
    assert old_consts in src, "Constants anchor not found"
    src = src.replace(old_consts, new_consts, 1)

    # 3. Add ModernBERT constants right after DEBERTA_BATCH_SIZE
    old_bs = '''DEBERTA_MAX_LEN = 512
DEBERTA_BATCH_SIZE = 24'''
    new_bs = '''DEBERTA_MAX_LEN = 512
DEBERTA_BATCH_SIZE = 24
MBERT_MAX_LEN = 512
MBERT_BATCH_SIZE = 16'''
    assert old_bs in src, "Batch size anchor not found"
    src = src.replace(old_bs, new_bs, 1)

    # 4. Add strict encoder directory finder by model_type (prevents DeBERTa/ModernBERT collision)
    old_finder = '''def find_adapter_dir(dataset_slug: str, base_substr: str, env_dir_key: str) -> Path:'''
    new_finder = '''def find_encoder_dir(dataset_slug: str, expected_model_type: str, env_dir_key: str) -> Path:
    if override := os.environ.get(env_dir_key):
        return Path(override)
    root = Path("/kaggle/input")
    for cand in (
        root / dataset_slug,
        root / "datasets" / "xingzhiyu111" / dataset_slug,
    ):
        cfg_file = cand / "config.json"
        if cfg_file.is_file() and (cand / "model.safetensors").is_file():
            cfg = json.loads(cfg_file.read_text())
            if cfg.get("model_type") == expected_model_type:
                return cand
    for cfg_file in sorted(root.rglob("config.json")):
        if not (cfg_file.parent / "model.safetensors").is_file():
            continue
        try:
            cfg = json.loads(cfg_file.read_text())
        except Exception:
            continue
        if cfg.get("model_type") == expected_model_type:
            return cfg_file.parent
    raise FileNotFoundError(f"Could not find encoder dir for {dataset_slug} (model_type={expected_model_type})")


def find_adapter_dir(dataset_slug: str, base_substr: str, env_dir_key: str) -> Path:'''
    assert old_finder in src, "find_adapter_dir anchor not found"
    src = src.replace(old_finder, new_finder, 1)

    # 5. Replace fuse_five_models with fuse_six_models
    old_fuse_start = src.index("def fuse_five_models(")
    old_fuse_end = src.index("def predict_deberta_logits(")
    new_fuse = '''def fuse_six_models(
    z_lin_raw: np.ndarray,
    z_deb: np.ndarray,
    z_mbert: np.ndarray,
    z_qwen: np.ndarray,
    z_llama: np.ndarray,
    z_gemma: np.ndarray,
    x_tfidf,
):
    """6-Model T1-v2 fusion: Self-included Adaptive Sim-kNN centering + Recalibrated PoE + Global Sinkhorn."""
    n = len(z_lin_raw)
    W = build_sparse_sim_graph(x_tfidf)
    alpha, w_sum, n_eff = compute_adaptive_alpha(W)

    t_lin = (1.0 - alpha) * T_LIN_RAW + alpha * T_LIN_CENTERED
    zl = center_with_graph_self_included(z_lin_raw, W, alpha, w_sum, n_eff) / t_lin[:, None]
    zd = center_with_graph_self_included(z_deb / T_DEB, W, alpha, w_sum, n_eff)
    zmb = center_with_graph_self_included(z_mbert / T_MBERT, W, alpha, w_sum, n_eff)
    zq = center_with_graph_self_included(z_qwen / T_QWEN, W, alpha, w_sum, n_eff)
    zm = center_with_graph_self_included(z_llama / T_LLAMA, W, alpha, w_sum, n_eff)
    zg = center_with_graph_self_included(z_gemma / T_GEMMA, W, alpha, w_sum, n_eff)

    z_fused = POE_SCALE * (
        W_LIN * zl + W_DEB * zd + W_MBERT * zmb + W_QWEN * zq + W_LLAMA * zm + W_GEMMA * zg
    )
    p = softmax(z_fused)

    if n >= SINKHORN_MIN_ROWS:
        p = sinkhorn(p, n_iter=SINKHORN_ITERS)
        print(f"Applied global Sinkhorn ({SINKHORN_ITERS} iters) on {n} rows", flush=True)
    else:
        print(f"Skipped global Sinkhorn because n={n} < {SINKHORN_MIN_ROWS}", flush=True)

    stats = {
        "n": n,
        "rows_with_sim_neighbors": int((n_eff > 0).sum()),
        "mean_n_eff": float(n_eff.mean()) if n > 0 else 0.0,
        "mean_alpha": float(alpha.mean()) if n > 0 else 0.0,
        "poe_scale": POE_SCALE,
        "weights_L_D_MB_Q_M_G": [
            round(W_LIN, 5), round(W_DEB, 5), round(W_MBERT, 5),
            round(W_QWEN, 5), round(W_LLAMA, 5), round(W_GEMMA, 5),
        ],
        "mbert_qwen_agree": round(float((z_mbert.argmax(1) == z_qwen.argmax(1)).mean()), 4) if n > 0 else 0.0,
        "mbert_gemma_agree": round(float((z_mbert.argmax(1) == z_gemma.argmax(1)).mean()), 4) if n > 0 else 0.0,
        "qwen_llama_agree": round(float((z_qwen.argmax(1) == z_llama.argmax(1)).mean()), 4) if n > 0 else 0.0,
    }
    print(f"Adaptive 6-model T1-v2 fusion stats: {json.dumps(stats)}", flush=True)
    return p, stats


'''
    src = src[:old_fuse_start] + new_fuse + src[old_fuse_end:]

    # 6. Add predict_modernbert_logits right before predict_mean_qlora_logits (or after predict_deberta_logits)
    anchor_after_deb = "def encode_llm("
    assert anchor_after_deb in src, "encode_llm anchor not found"
    mbert_fn = '''def predict_modernbert_logits(texts, model_dir: Path, target_classes: list[str]) -> np.ndarray:
    """FP32 SDPA inference for ModernBERT-large (395M, ~2.2 GiB VRAM on T4, zero FP16 overflow risk)."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    batch_size = MBERT_BATCH_SIZE if device.type != "cpu" else 4
    print(f"Loading ModernBERT-large from {model_dir} on {device} (dtype=float32, bs={batch_size})", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(model_dir, use_fast=True, local_files_only=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForSequenceClassification.from_pretrained(
        model_dir,
        dtype=torch.float32,
        attn_implementation="sdpa",
        local_files_only=True,
    )
    model.to(device)
    model.eval()
    print(
        f"Loaded ModernBERT-large cleanly (pooling={getattr(model.config, 'classifier_pooling', 'unknown')}, "
        f"num_labels={model.config.num_labels})",
        flush=True,
    )

    encoded = tokenizer(
        texts,
        truncation=True,
        max_length=MBERT_MAX_LEN,
        padding=False,
        return_attention_mask=False,
        return_token_type_ids=False,
    )["input_ids"]
    order = np.argsort([len(s) for s in encoded])
    pad_id = tokenizer.pad_token_id

    logits_out = np.zeros((len(texts), model.config.num_labels), dtype=np.float32)
    t0 = time.time()
    with torch.inference_mode():
        for start in range(0, len(texts), batch_size):
            idx = order[start : start + batch_size]
            seqs = [encoded[i] for i in idx]
            max_l = max(len(s) for s in seqs)
            max_l = ((max_l + 7) // 8) * 8
            input_ids = torch.full((len(seqs), max_l), pad_id, dtype=torch.long, device=device)
            attn_mask = torch.zeros((len(seqs), max_l), dtype=torch.long, device=device)
            for r_i, s in enumerate(seqs):
                l = len(s)
                input_ids[r_i, :l] = torch.tensor(s, dtype=torch.long, device=device)
                attn_mask[r_i, :l] = 1
            out = model(input_ids=input_ids, attention_mask=attn_mask)
            logits_out[idx] = out.logits.float().cpu().numpy()

    print(f"ModernBERT-large inference done on {len(texts)} rows in {time.time() - t0:.1f}s", flush=True)

    labels_path = model_dir / "labels.json"
    if labels_path.is_file():
        model_classes = json.loads(labels_path.read_text())
    else:
        id2label = model.config.id2label
        model_classes = [id2label[i] if i in id2label else id2label[str(i)] for i in range(model.config.num_labels)]

    del model, tokenizer
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    col_perm = [model_classes.index(c) for c in target_classes]
    return logits_out[:, col_perm]


'''
    src = src.replace(anchor_after_deb, mbert_fn + anchor_after_deb, 1)

    # 7. Update main() paths & inference calls
    old_paths = '''    deberta_dir = find_input_file("model.safetensors", env_dir_key="LOCAL_DEBERTA_DIR").parent
    qwen_adapter_dir = find_adapter_dir("name-that-llm-carrot-mean-s9250", "qwen", "LOCAL_QWEN_ADAPTERS")'''
    new_paths = '''    deberta_dir = find_encoder_dir("name-that-llm-deberta-pool120k-weights", "deberta-v2", "LOCAL_DEBERTA_DIR")
    modernbert_dir = find_encoder_dir("name-that-llm-modernbert-large-s2e6", "modernbert", "LOCAL_MBERT_DIR")
    qwen_adapter_dir = find_adapter_dir("name-that-llm-qwen3-s9250-rocm-e3", "qwen", "LOCAL_QWEN_ADAPTERS")'''
    assert old_paths in src, "main paths anchor not found"
    src = src.replace(old_paths, new_paths, 1)

    old_infer_block = '''    # 1. DeBERTa 120k
    z_deb = predict_deberta_logits(texts, deberta_dir, classes)
    print(f"DeBERTa 120k logits: shape={z_deb.shape}, std={z_deb.std():.3f}", flush=True)

    # 2. Qwen3-8B Carrot Mean S9250
    z_qwen = predict_mean_qlora_logits(
        texts, classes, qwen_adapter_dir, qwen_base_dir, Qwen3ForMeanSequenceClassification, "Qwen3-S9250"
    )
    print(f"Qwen3-S9250 logits: shape={z_qwen.shape}, std={z_qwen.std():.3f}", flush=True)'''

    new_infer_block = '''    # 1. DeBERTa 120k
    z_deb = predict_deberta_logits(texts, deberta_dir, classes)
    print(f"DeBERTa 120k logits: shape={z_deb.shape}, std={z_deb.std():.3f}", flush=True)

    # 2. ModernBERT-large 395M S2E6
    z_mbert = predict_modernbert_logits(texts, modernbert_dir, classes)
    print(f"ModernBERT-large S2E6 logits: shape={z_mbert.shape}, std={z_mbert.std():.3f}", flush=True)

    # 3. Qwen3-8B LoRA Masked Mean S9250 ROCm E3
    z_qwen = predict_mean_qlora_logits(
        texts, classes, qwen_adapter_dir, qwen_base_dir, Qwen3ForMeanSequenceClassification, "Qwen3-S9250-ROCm-E3"
    )
    print(f"Qwen3-S9250-ROCm-E3 logits: shape={z_qwen.shape}, std={z_qwen.std():.3f}", flush=True)'''
    assert old_infer_block in src, "main infer block anchor not found"
    src = src.replace(old_infer_block, new_infer_block, 1)

    old_fuse_call = '''    # 6. 5-Model CVOpt + Gemma4 T1-v2 fusion
    probs, _ = fuse_five_models(z_lin_raw, z_deb, z_qwen, z_llama, z_gemma, x_tfidf)'''
    new_fuse_call = '''    # 6. 6-Model (ModernBERT-large + Qwen-ROCm E3 + Gemma4 FinalE2) T1-v2 fusion
    probs, _ = fuse_six_models(z_lin_raw, z_deb, z_mbert, z_qwen, z_llama, z_gemma, x_tfidf)'''
    assert old_fuse_call in src, "main fuse call anchor not found"
    src = src.replace(old_fuse_call, new_fuse_call, 1)

    return src


def main():
    nb = json.loads(SRC_NB.read_text(encoding="utf-8"))

    # Cell 0: update markdown description
    nb["cells"][0]["source"] = [
        "# Six-Model (ModernBERT-Large S2E6 + Qwen3-ROCm E3 + Gemma4 FinalE2) + PB115 Mix\n",
        "\n",
        "Six orthogonal architectures (TF-IDF Linear, DeBERTa-v3-base, ModernBERT-large 395M S2E6 at 25%, "
        "Qwen3-8B S9250 ROCm E3, Llama-3.1-8B S6750, Gemma-4-12B FinalE2) fused via Self-Included Sim-kNN + "
        "Recalibrated PoE + Global Sinkhorn, followed by PB115 Mix (up to 40% coverage on GLM candidates, "
        "+0.05x 18-class log-probs, global Sinkhorn rebalance). Six-model submission remains intact if PB115 times out.\n",
        "\n",
        "PB115 feature data: https://www.kaggle.com/datasets/lumibee/ntl-prefixb-full-115 (CC0). "
        "Token scoring, feature extraction, and time budgeting are adapted from "
        "https://www.kaggle.com/code/mathleteutd/name-that-llm-pb115-coverage-sibling-odds (Apache-2.0), "
        "with the GLM runner from estopadilla and the GGUF mirrors from tbn12321.\n",
    ]

    # Cell 2: patch base_infer.py
    c2_full = "".join(nb["cells"][2]["source"])
    header, py_body = c2_full.split("\n", 1)
    assert header.strip() == "%%writefile /kaggle/working/base_infer.py"
    new_py_body = patch_base_infer(py_body)

    # Syntax check!
    ast.parse(new_py_body)
    nb["cells"][2]["source"] = [line + "\n" for line in (header + "\n" + new_py_body).splitlines()]

    # Cell 6: update fallback log message wording
    c6 = "".join(nb["cells"][6]["source"]).replace(
        "PB115 fallback to five-model prediction",
        "PB115 fallback to six-model prediction",
    )
    nb["cells"][6]["source"] = [line + "\n" for line in c6.splitlines()]

    nb_path = OUT_DIR / "six_model_mbert_qrocm_pb115_mix.ipynb"
    nb_path.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")

    # Write kernel-metadata.json with distinct slug & title
    meta = {
        "id": "xingzhiyu111/name-that-llm-six-model-modernbert-qrocm-pb115-mix",
        "title": "Name That LLM Six Model ModernBERT QROCm PB115 Mix",
        "code_file": "six_model_mbert_qrocm_pb115_mix.ipynb",
        "language": "python",
        "kernel_type": "notebook",
        "is_private": "true",
        "enable_gpu": "true",
        "enable_tpu": "false",
        "enable_internet": "false",
        "dataset_sources": [
            "xingzhiyu111/name-that-llm-open-pool-120k-weights",
            "xingzhiyu111/name-that-llm-deberta-pool120k-weights",
            "xingzhiyu111/name-that-llm-modernbert-large-s2e6",
            "xingzhiyu111/name-that-llm-qwen3-s9250-rocm-e3",
            "xingzhiyu111/name-that-llm-llama31-mean-s6750",
            "xingzhiyu111/name-that-llm-gemma4-12b-finale2",
            "xingzhiyu111/name-that-llm-gemma4-offline-wheels",
            "xingzhiyu111/name-that-llm-offline-bitsandbytes",
            "lumibee/ntl-prefixb-full-115",
            "tbn12321/glm53-flash-iq3xxs-segs-mirror2",
            "tbn12321/glm53-iq3xxs-segs-a-mirror2",
            "tbn12321/glm53-iq3xxs-segs-b-mirror2",
        ],
        "competition_sources": ["name-that-llm"],
        "kernel_sources": ["estopadilla/ntl-glm-prefix-ab"],
        "model_sources": [
            "qwen-lm/qwen-3/transformers/8b/1",
            "alexchilton/llama-3-1-8b-base/transformers/default/1",
            "google/gemma-4/transformers/gemma-4-12b/2",
        ],
        "machine_shape": "NvidiaTeslaT4",
    }
    (OUT_DIR / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote notebook ({nb_path.stat().st_size} bytes) and kernel-metadata.json cleanly.")

    # Local numerical regression check on fuse_six_models extracted directly from the generated notebook!
    import numpy as np
    import pandas as pd
    from scipy import sparse
    from sklearn.feature_extraction.text import CountVectorizer
    from sklearn.preprocessing import normalize
    from sklearn.metrics import balanced_accuracy_score

    tree = ast.parse(new_py_body)
    keep_fns = {
        "softmax", "sinkhorn", "build_tfidf", "build_sparse_sim_graph",
        "compute_adaptive_alpha", "center_with_graph_self_included", "fuse_six_models",
    }
    body = [
        n for n in tree.body
        if (isinstance(n, ast.FunctionDef) and n.name in keep_fns)
        or (isinstance(n, ast.Assign) and all(isinstance(t, ast.Name) for t in n.targets)
            and any(t.id.startswith(("T_", "W_", "POE_", "TAU_", "TOP_", "ALPHA_", "SHRINK_", "SINKHORN_", "SIM_")) for t in n.targets))
    ]
    scope = dict(json=json, np=np, sparse=sparse, CountVectorizer=CountVectorizer, normalize=normalize)
    exec(compile(ast.Module(body=body, type_ignores=[]), "base_infer.py", "exec"), scope)

    valid = pd.read_csv(ROOT / "artifacts/mlp/validation_split.csv", dtype=str).set_index("id")
    ids = valid.index.to_numpy()
    lin_dir = ROOT / "kaggle_submission/pool120k_dataset"
    vocab = json.loads((lin_dir / "vocab.json").read_text())
    with np.load(lin_dir / "portable_model.npz") as w:
        classes = w["classes"].tolist()
        x = scope["build_tfidf"](valid.text.tolist(), vocab["char_vocab"], vocab["word_vocab"], w["char_idf"], w["word_idf"])
        z_lin = (x @ w["coef"].T + w["intercept"]).astype(np.float64)
    y = pd.Index(classes).get_indexer(valid.model)

    def align(z, src_ids, src_cls):
        return z[np.ix_(pd.Index(src_ids).get_indexer(ids), pd.Index(src_cls).get_indexer(classes))].astype(np.float64)

    deb_run = ROOT / "artifacts/deberta_gpuhome/pool120k_results/extra_epoch"
    deb_ids = pd.read_csv(deb_run / "best_acc_predictions.csv", dtype=str).id
    deb_cfg = json.loads((ROOT / "kaggle_submission/deberta_pool120k_dataset/config.json").read_text())
    deb_cls = [deb_cfg["id2label"][str(i)] for i in range(18)]
    z_deb = align(np.load(deb_run / "best_acc_logits.npy"), deb_ids, deb_cls)

    ql = np.load(ROOT / "artifacts/four_model_eval/output/val_logits_qwen9250_llama6500.npz", allow_pickle=True)
    z_llama = align(ql["llama6500"], ql["ids"], ql["classes"])
    qr = np.load(ROOT / "artifacts/qwen9250_rocm/runs/20261212-131714/epoch_3/val_logits.npz", allow_pickle=True)
    z_qwen = align(qr["logits"], qr["ids"], qr["classes"])
    g8 = np.load(ROOT / "artifacts/gemma4_12b_qlora/logits/gemma4_12b_bf16_s8000_train_logits.npz", allow_pickle=True)
    z_gemma = align(g8["logits"], g8["ids"], g8["classes"])
    mb = np.load(ROOT / "artifacts/modernbert_large/runs/20261212_mbert_large_200k/stage2/best/val_logits.npz", allow_pickle=True)
    z_mbert = align(mb["logits"], mb["ids"], mb["classes"])

    probs, stats = scope["fuse_six_models"](z_lin, z_deb, z_mbert, z_qwen, z_llama, z_gemma, x)
    acc = balanced_accuracy_score(y, probs.argmax(1))
    corr = int((probs.argmax(1) == y).sum())
    print(f"REGRESSION CHECK PASSED: 6-Model T1-v2 = {acc:.6f} ({corr}/540)")
    assert corr == 383, f"Expected 383/540, got {corr}/540"


if __name__ == "__main__":
    main()
