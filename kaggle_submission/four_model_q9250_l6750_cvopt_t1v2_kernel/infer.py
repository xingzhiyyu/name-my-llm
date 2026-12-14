"""Kaggle inference script for Name That LLM (4-Model T1-v2):
Self-Included SimKNN Topic-Residual Centering + Recalibrated PoE + Global Sinkhorn
combining 4 orthogonal models across 4 architectures/tokenizers:
  1) TF-IDF (char 2-5 + word 1-2) Linear 120k
  2) DeBERTa-v3-base 120k (bidirectional encoder)
  3) Qwen3-8B QLoRA Carrot Mean S9250 (151k BPE, fold0 57.41%)
  4) Meta-Llama-3.1-8B QLoRA Carrot Mean S6750 (128k tiktoken, fold0 56.48%, loss 1.1599)
"""
import gc
import json
import os
import subprocess
import sys

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
from pathlib import Path


def install_offline_runtime():
    wheels = sorted(Path("/kaggle/input").rglob("bitsandbytes-0.49.2-*.whl"))
    if wheels:
        subprocess.run(
            [sys.executable, "-m", "pip", "install", "--no-index", "--no-deps", str(wheels[0])],
            check=True,
        )


if __name__ == "__main__":
    install_offline_runtime()

import numpy as np
import pandas as pd
import torch
from peft import PeftModel, prepare_model_for_kbit_training
from scipy import sparse
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.preprocessing import normalize
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    BitsAndBytesConfig,
    LlamaForSequenceClassification,
    Qwen3ForSequenceClassification,
)
from transformers.modeling_outputs import SequenceClassifierOutputWithPast

# Calibrated individual temperatures
T_LIN_RAW = 0.6540
T_LIN_CENTERED = 0.3930
T_DEB = 1.0620
T_QWEN = 1.0140
T_LLAMA = 1.0340

# 4-Model symmetric fusion weights (2 orthogonal 8B LLMs + Encoder + Char/Word Linear)
W_LIN = 0.232
W_DEB = 0.190
W_QWEN = 0.257
W_LLAMA = 0.321
POE_SCALE = 1.362

# Adaptive text-only TF-IDF similarity graph parameters (zero prompt_id, N-invariant)
TAU_SIM = 0.175
TOP_K = 20
ALPHA_MAX = 1.0
SHRINK_M0 = 2.0

# Global Sinkhorn only (local CC-Sinkhorn permanently disabled after LB A/B: 0.584 vs 0.579)
SINKHORN_ITERS = 30
SINKHORN_MIN_ROWS = 100

DEBERTA_MAX_LEN = 512
DEBERTA_BATCH_SIZE = 24
LLM_BATCH_SIZE = 8
SIM_BLOCK_SIZE = 512


def find_input_file(filename: str, env_dir_key: str | None = None) -> Path:
    if env_dir_key and os.environ.get(env_dir_key):
        p = Path(os.environ[env_dir_key])
        if p.is_file():
            return p
        cand = p / filename
        if cand.exists():
            return cand
        raise FileNotFoundError(f"Expected {filename} under {p}")

    root = Path("/kaggle/input")
    direct_candidates = [
        root / "name-that-llm" / filename,
        root / "competitions" / "name-that-llm" / filename,
        root / "name-that-llm-open-pool-120k-weights" / filename,
        root / "datasets" / "xingzhiyu111" / "name-that-llm-open-pool-120k-weights" / filename,
        root / "name-that-llm-deberta-pool120k-weights" / filename,
        root / "datasets" / "xingzhiyu111" / "name-that-llm-deberta-pool120k-weights" / filename,
    ]
    for path in direct_candidates:
        if path.exists():
            return path
    matches = sorted(root.rglob(filename))
    if not matches:
        raise FileNotFoundError(f"Could not find {filename} under {root}")
    return matches[0]


def find_adapter_dir(dataset_slug: str, base_substr: str, env_dir_key: str) -> Path:
    if override := os.environ.get(env_dir_key):
        return Path(override)
    root = Path("/kaggle/input")
    for cand in (
        root / dataset_slug,
        root / "datasets" / "xingzhiyu111" / dataset_slug,
    ):
        if (cand / "adapter_config.json").is_file():
            return cand
    for cfg_path in sorted(root.rglob("adapter_config.json")):
        cfg = json.loads(cfg_path.read_text())
        base_name = str(cfg.get("base_model_name_or_path", "")).lower()
        if base_substr in base_name:
            return cfg_path.parent
    raise FileNotFoundError(f"Could not find adapter directory for {dataset_slug} ({base_substr})")


def find_llm_base_path(model_type: str, hidden_size: int, num_layers: int, env_key: str) -> Path:
    if override := os.environ.get(env_key):
        return Path(override)
    for index in sorted(Path("/kaggle/input").rglob("model.safetensors.index.json")):
        config_file = index.parent / "config.json"
        if config_file.is_file():
            config = json.loads(config_file.read_text())
            if (
                config.get("model_type") == model_type
                and config.get("hidden_size") == hidden_size
                and config.get("num_hidden_layers") == num_layers
                and not config.get("quantization_config")
            ):
                return index.parent
    raise FileNotFoundError(
        f"Unquantized base model not found for model_type={model_type}, hidden={hidden_size}, layers={num_layers}"
    )


def softmax(z: np.ndarray) -> np.ndarray:
    z = z.astype(np.float64)
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def sinkhorn(probs: np.ndarray, n_iter: int = SINKHORN_ITERS) -> np.ndarray:
    q = np.clip(probs.astype(np.float64), 1e-12, None)
    num_classes = q.shape[1]
    for _ in range(n_iter):
        q /= q.mean(axis=0, keepdims=True) * num_classes
        q /= q.sum(axis=1, keepdims=True)
    return q


def build_tfidf(texts, char_vocab, word_vocab, char_idf, word_idf):
    char_cv = CountVectorizer(
        analyzer="char",
        ngram_range=(2, 5),
        lowercase=True,
        vocabulary=char_vocab,
        dtype=np.float32,
    )
    word_cv = CountVectorizer(
        analyzer="word",
        ngram_range=(1, 2),
        lowercase=True,
        token_pattern=r"(?u)\b\w\w+\b",
        vocabulary=word_vocab,
        dtype=np.float32,
    )

    def _transform(cv, idf):
        mat = cv.transform(texts).astype(np.float32)
        if mat.nnz > 0:
            mat.data = 1.0 + np.log(mat.data)
        mat = mat @ sparse.diags(idf, format="csr")
        return normalize(mat, norm="l2", copy=False)

    return sparse.hstack([_transform(char_cv, char_idf), _transform(word_cv, word_idf)], format="csr")


def build_sparse_sim_graph(
    x_tfidf,
    tau_sim: float = TAU_SIM,
    top_k: int = TOP_K,
    block_size: int = SIM_BLOCK_SIZE,
):
    """Build sparse similarity-weighted kNN graph W in chunks so memory stays O(N * top_k)."""
    n = x_tfidf.shape[0]
    if n <= 1:
        return sparse.csr_matrix((n, n), dtype=np.float64)

    x_unit = normalize(x_tfidf.astype(np.float32), norm="l2", copy=True)
    x_unit_t = x_unit.T.tocsc()

    w_rows, w_cols, w_vals = [], [], []
    for start in range(0, n, block_size):
        end = min(start + block_size, n)
        block = (x_unit[start:end] @ x_unit_t).toarray().astype(np.float64)
        for local_i in range(end - start):
            global_i = start + local_i
            row = block[local_i]
            row[global_i] = 0.0
            cand = np.flatnonzero(row >= tau_sim)
            if cand.size > 0:
                if cand.size > top_k:
                    top = cand[np.argpartition(row[cand], -top_k)[-top_k:]]
                else:
                    top = cand
                w_rows.append(np.full(top.size, global_i, dtype=np.int32))
                w_cols.append(top.astype(np.int32))
                w_vals.append(row[top] - tau_sim + 1e-6)

    if w_rows:
        return sparse.csr_matrix(
            (np.concatenate(w_vals), (np.concatenate(w_rows), np.concatenate(w_cols))),
            shape=(n, n),
            dtype=np.float64,
        )
    return sparse.csr_matrix((n, n), dtype=np.float64)


def compute_adaptive_alpha(W: sparse.csr_matrix, alpha_max: float = ALPHA_MAX, m0: float = SHRINK_M0):
    w_sum = np.asarray(W.sum(axis=1)).ravel()
    w_sq = np.asarray(W.multiply(W).sum(axis=1)).ravel()
    n_eff = np.where(w_sq > 0, (w_sum ** 2) / np.maximum(w_sq, 1e-12), 0.0)
    alpha = alpha_max * (n_eff / (n_eff + m0))
    return alpha, w_sum, n_eff


def center_with_graph_self_included(
    z: np.ndarray, W: sparse.csr_matrix, alpha: np.ndarray, w_sum: np.ndarray, n_eff: np.ndarray
) -> np.ndarray:
    """Subtract self-included neighborhood mean (prevents small-cluster logit inflation)."""
    z = z.astype(np.float64)
    if W.nnz == 0:
        return z
    w_self = np.where(n_eff > 0, w_sum / np.maximum(n_eff, 1e-12), 1.0)
    denom = w_sum + w_self
    nb_sum = W @ z + w_self[:, None] * z
    mean_nb = nb_sum / np.maximum(denom[:, None], 1e-12)
    return z - alpha[:, None] * mean_nb


def fuse_four_models(
    z_lin_raw: np.ndarray,
    z_deb: np.ndarray,
    z_qwen: np.ndarray,
    z_llama: np.ndarray,
    x_tfidf,
):
    """4-Model T1-v2 fusion: Self-included Adaptive Sim-kNN centering + Recalibrated PoE + Global Sinkhorn."""
    n = len(z_lin_raw)
    W = build_sparse_sim_graph(x_tfidf)
    alpha, w_sum, n_eff = compute_adaptive_alpha(W)

    t_lin = (1.0 - alpha) * T_LIN_RAW + alpha * T_LIN_CENTERED
    zl = center_with_graph_self_included(z_lin_raw, W, alpha, w_sum, n_eff) / t_lin[:, None]
    zd = center_with_graph_self_included(z_deb / T_DEB, W, alpha, w_sum, n_eff)
    zq = center_with_graph_self_included(z_qwen / T_QWEN, W, alpha, w_sum, n_eff)
    zm = center_with_graph_self_included(z_llama / T_LLAMA, W, alpha, w_sum, n_eff)

    z_fused = POE_SCALE * (W_LIN * zl + W_DEB * zd + W_QWEN * zq + W_LLAMA * zm)
    p = softmax(z_fused)

    if n >= SINKHORN_MIN_ROWS:
        p = sinkhorn(p, n_iter=SINKHORN_ITERS)
        print(f"Applied global Sinkhorn ({SINKHORN_ITERS} iters) on {n} rows", flush=True)
    else:
        print(f"Skipped global Sinkhorn because n={n} < {SINKHORN_MIN_ROWS}", flush=True)

    qwen_llama_agree = float((z_qwen.argmax(axis=1) == z_llama.argmax(axis=1)).mean()) if n > 0 else 0.0
    stats = {
        "n": n,
        "rows_with_sim_neighbors": int((n_eff > 0).sum()),
        "mean_n_eff": float(n_eff.mean()) if n > 0 else 0.0,
        "mean_alpha": float(alpha.mean()) if n > 0 else 0.0,
        "include_self": True,
        "poe_scale": POE_SCALE,
        "weights": [W_LIN, W_DEB, W_QWEN, W_LLAMA],
        "qwen_llama_raw_agree": round(qwen_llama_agree, 4),
        "local_cc_sinkhorn": False,
    }
    print(f"Adaptive 4-model T1-v2 fusion stats: {json.dumps(stats)}", flush=True)
    return p, stats


def predict_deberta_logits(texts, model_dir: Path, target_classes: list[str]) -> np.ndarray:
    force_cpu = os.environ.get("FORCE_CPU", "0") == "1"
    device = torch.device(
        "cpu" if force_cpu
        else ("cuda" if torch.cuda.is_available()
              else ("mps" if hasattr(torch.backends, "mps") and torch.backends.mps.is_available() else "cpu"))
    )
    dtype = torch.float16 if device.type == "cuda" else torch.float32
    batch_size = DEBERTA_BATCH_SIZE if device.type != "cpu" else 8
    print(f"Loading DeBERTa 120k from {model_dir} on {device} (dtype={dtype}, bs={batch_size})", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(model_dir, use_fast=False, local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_dir, dtype=dtype, local_files_only=True
    )
    model.to(device)
    model.eval()

    id2label = {int(k): v for k, v in model.config.id2label.items()}
    deb_classes = [id2label[i] for i in range(len(id2label))]
    assert set(deb_classes) == set(target_classes), (
        f"Class set mismatch: {set(deb_classes)} vs {set(target_classes)}"
    )
    col_perm = [deb_classes.index(c) for c in target_classes]

    order = np.argsort([len(t) for t in texts], kind="stable")
    n = len(texts)
    logits = np.zeros((n, len(target_classes)), dtype=np.float32)

    with torch.inference_mode():
        for start in range(0, n, batch_size):
            idx = order[start : start + batch_size]
            batch_texts = [texts[i] for i in idx]
            enc = tokenizer(
                batch_texts,
                padding=True,
                pad_to_multiple_of=8,
                truncation=True,
                max_length=DEBERTA_MAX_LEN,
                return_token_type_ids=False,
                return_tensors="pt",
            )
            enc = {k: v.to(device) for k, v in enc.items()}
            out = model(**enc).logits.float().cpu().numpy()
            logits[idx] = out[:, col_perm]
            if (start // batch_size) % 25 == 0 and start > 0:
                print(f"DeBERTa progress: {min(start + batch_size, n)}/{n}", flush=True)

    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return logits


def encode_llm(texts, tokenizer, label: str):
    features = []
    truncated = 0
    for start in range(0, len(texts), 128):
        batch = tokenizer(
            texts[start : start + 128],
            add_special_tokens=False,
            truncation=False,
            return_attention_mask=False,
        )["input_ids"]
        for ids in batch:
            if not ids:
                ids = [tokenizer.eos_token_id]
            if len(ids) > 1024:
                ids = ids[:768] + ids[-256:]
                truncated += 1
            features.append({"input_ids": ids})
    print(f"Tokenized {len(features)} rows for {label}, truncated {truncated}", flush=True)
    return features


def collate_llm(examples, tokenizer):
    features = [{"input_ids": example["input_ids"]} for example in examples]
    return tokenizer.pad(features, padding=True, pad_to_multiple_of=8, return_tensors="pt")


@torch.inference_mode()
def batch_llm_logits(model, batch, dtype):
    with torch.autocast("cuda", dtype=dtype):
        return model(**{name: tensor.to("cuda") for name, tensor in batch.items()}).logits.float().cpu()


def predict_llm_batches(model, features, tokenizer, batch_size, dtype, label: str):
    model.eval()
    lengths = np.array([len(example["input_ids"]) for example in features])
    order = np.argsort(lengths, kind="stable")
    logits = np.empty((len(features), model.config.num_labels), dtype=np.float32)
    for start in range(0, len(order), batch_size):
        rows = order[start : start + batch_size]
        batch = collate_llm([features[i] for i in rows], tokenizer)
        logits[rows] = batch_llm_logits(model, batch, dtype).detach().numpy()
        if (start // batch_size + 1) % 25 == 0 or start + batch_size >= len(order):
            print(f"{label} progress: {min(start + batch_size, len(order))}/{len(order)}", flush=True)
    if not np.isfinite(logits).all():
        raise ValueError(f"Non-finite {label} inference logits")
    return logits


class MeanSequenceClassification:
    def forward(
        self,
        input_ids=None,
        attention_mask=None,
        position_ids=None,
        past_key_values=None,
        inputs_embeds=None,
        labels=None,
        use_cache=None,
        **kwargs,
    ):
        if attention_mask is None or attention_mask.ndim != 2:
            raise ValueError("Mean pooling requires a two-dimensional token attention mask")
        outputs = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            **kwargs,
        )
        mask = attention_mask.unsqueeze(-1).to(dtype=torch.bool)
        hidden = outputs.last_hidden_state
        summed = hidden.masked_fill(~mask, 0).sum(dim=1, dtype=torch.float32)
        count = mask.sum(dim=1).clamp_min(1)
        logits = self.score((summed / count).to(dtype=hidden.dtype))
        loss = None if labels is None else torch.nn.functional.cross_entropy(logits.float(), labels)
        return SequenceClassifierOutputWithPast(
            loss=loss,
            logits=logits,
            past_key_values=outputs.past_key_values,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
        )


class Qwen3ForMeanSequenceClassification(MeanSequenceClassification, Qwen3ForSequenceClassification):
    pass


class LlamaForMeanSequenceClassification(MeanSequenceClassification, LlamaForSequenceClassification):
    pass


def predict_mean_qlora_logits(
    texts,
    target_classes: list[str],
    adapter_folder: Path,
    model_dir: Path,
    model_cls,
    label: str,
) -> np.ndarray:
    metadata = json.loads((adapter_folder / "pooling.json").read_text())
    if metadata.get("pooling") != "mean":
        raise ValueError(f"{label} classifier requires a mean-pooling adapter")

    labels_file = adapter_folder / "labels.json"
    if labels_file.is_file():
        adapter_classes = json.loads(labels_file.read_text())
        assert set(adapter_classes) == set(target_classes), (
            f"{label} class mismatch: {adapter_classes} vs {target_classes}"
        )
    else:
        adapter_classes = sorted(target_classes)

    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    tokenizer = AutoTokenizer.from_pretrained(model_dir, use_fast=True, local_files_only=True)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    print(f"Loading {label} base from {model_dir} (dtype={dtype})", flush=True)
    model = model_cls.from_pretrained(
        model_dir,
        num_labels=len(adapter_classes),
        id2label=dict(enumerate(adapter_classes)),
        label2id={c: idx for idx, c in enumerate(adapter_classes)},
        use_cache=False,
        pad_token_id=tokenizer.pad_token_id,
        dtype=dtype,
        attn_implementation="sdpa",
        local_files_only=True,
        quantization_config=BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=dtype,
        ),
        device_map={"": 0},
    )
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=False)
    model = PeftModel.from_pretrained(model, adapter_folder, adapter_name="adapter")
    print(f"Loaded {label} adapter from {adapter_folder}", flush=True)

    features = encode_llm(texts, tokenizer, label=label)
    raw_logits = predict_llm_batches(model, features, tokenizer, batch_size=LLM_BATCH_SIZE, dtype=dtype, label=label)
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    col_perm = [adapter_classes.index(c) for c in target_classes]
    return raw_logits[:, col_perm]


def main():
    test_path = find_input_file("test.csv", env_dir_key="LOCAL_TEST_CSV")
    vocab_path = find_input_file("vocab.json", env_dir_key="LOCAL_LINEAR_DIR")
    weights_path = find_input_file("portable_model.npz", env_dir_key="LOCAL_LINEAR_DIR")
    deberta_dir = find_input_file("model.safetensors", env_dir_key="LOCAL_DEBERTA_DIR").parent
    qwen_adapter_dir = find_adapter_dir("name-that-llm-carrot-mean-s9250", "qwen", "LOCAL_QWEN_ADAPTERS")
    llama_adapter_dir = find_adapter_dir("name-that-llm-llama31-mean-s6750", "llama", "LOCAL_LLAMA_ADAPTERS")
    qwen_base_dir = find_llm_base_path("qwen3", 4096, 36, "LOCAL_QWEN_DIR")
    llama_base_dir = find_llm_base_path("llama", 4096, 32, "LOCAL_LLAMA_DIR")

    test = pd.read_csv(test_path, dtype=str, keep_default_na=False, na_filter=False)
    if test.empty or not test.id.is_unique:
        raise ValueError("Expected nonempty test data with unique IDs")
    texts = test.text.tolist()
    print(f"Loaded test set: {len(texts)} rows", flush=True)

    vocab = json.loads(vocab_path.read_text(encoding="utf-8"))
    with np.load(weights_path) as weights:
        classes = [str(c) for c in weights["classes"]]

    # 1. DeBERTa 120k (GPU -> free VRAM)
    z_deb = predict_deberta_logits(texts, deberta_dir, classes)
    print(f"DeBERTa 120k logits computed: shape={z_deb.shape}, std={z_deb.std():.3f}", flush=True)

    # 2. Qwen3-8B Carrot Mean S9250 (GPU -> free VRAM)
    z_qwen = predict_mean_qlora_logits(
        texts, classes, qwen_adapter_dir, qwen_base_dir, Qwen3ForMeanSequenceClassification, "Qwen3-S9250"
    )
    print(f"Qwen3-S9250 logits computed: shape={z_qwen.shape}, std={z_qwen.std():.3f}", flush=True)

    # 3. Meta-Llama-3.1-8B Carrot Mean S6500 (GPU -> free VRAM)
    z_llama = predict_mean_qlora_logits(
        texts, classes, llama_adapter_dir, llama_base_dir, LlamaForMeanSequenceClassification, "Llama31-S6750"
    )
    print(f"Llama31-S6750 logits computed: shape={z_llama.shape}, std={z_llama.std():.3f}", flush=True)

    # 4. TF-IDF Linear 120k raw logits
    with np.load(weights_path) as weights:
        x_tfidf = build_tfidf(
            texts,
            vocab["char_vocab"],
            vocab["word_vocab"],
            weights["char_idf"],
            weights["word_idf"],
        )
        z_lin_raw = (x_tfidf @ weights["coef"].T + weights["intercept"]).astype(np.float64)
    print(f"Linear raw logits computed: shape={z_lin_raw.shape}, std={z_lin_raw.std():.3f}", flush=True)

    # 5. 4-Model T1-v2 fusion
    probs, _ = fuse_four_models(z_lin_raw, z_deb, z_qwen, z_llama, x_tfidf)
    if not np.isfinite(probs).all():
        raise ValueError("Non-finite fused probabilities")

    preds = np.asarray(classes)[probs.argmax(axis=1)]
    output = Path(os.environ.get("LOCAL_OUTPUT_PARQUET", "/kaggle/working/submission.parquet"))
    output.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"id": test.id, "model": preds}).to_parquet(output, index=False)
    print(f"Wrote {len(test)} predictions to {output}", flush=True)


if __name__ == "__main__":
    main()
