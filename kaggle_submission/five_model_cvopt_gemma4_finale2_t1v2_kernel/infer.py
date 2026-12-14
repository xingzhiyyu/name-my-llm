"""Kaggle inference script for Name That LLM (5-Model CVOpt + Gemma4 12B FinalE2, T1-v2):
Self-Included SimKNN Topic-Residual Centering + Recalibrated PoE + Global Sinkhorn
combining 5 orthogonal models across 5 architectures/tokenizers:
  1) TF-IDF (char 2-5 + word 1-2) Linear 120k
  2) DeBERTa-v3-base 120k (bidirectional encoder)
  3) Qwen3-8B QLoRA Carrot Mean S9250 (151k BPE)
  4) Meta-Llama-3.1-8B QLoRA Carrot Mean S6750 (128k tiktoken)
  5) Gemma-4-12B LoRA Masked Mean FinalE2 (262k SentencePiece; Stage-1 S8000 + Stage-2 2-epoch official FT)
"""
import gc
import json
import os
import subprocess
import sys
import time
import types

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
from pathlib import Path


def install_offline_runtime():
    root = Path("/kaggle/input")
    if not root.exists():
        return

    # 1. bitsandbytes (prefer 0.50.2, fallback to 0.49.2)
    bnb_wheels = sorted(root.rglob("bitsandbytes-0.50.2-*.whl")) or sorted(root.rglob("bitsandbytes-0.49.2-*.whl"))
    if bnb_wheels:
        subprocess.run(
            [sys.executable, "-m", "pip", "install", "--no-index", "--no-deps", str(bnb_wheels[0])],
            check=True,
        )

    # 2. transformers (only install offline 5.24.1 if Gemma4UnifiedForConditionalGeneration is unavailable)
    need_transformers = False
    try:
        subprocess.run(
            [sys.executable, "-c", "from transformers import Gemma4UnifiedForConditionalGeneration"],
            check=True,
        )
    except Exception:
        need_transformers = True
    if need_transformers:
        tf_wheels = sorted(root.rglob("transformers-5.24.1-*.whl"))
        if tf_wheels:
            subprocess.run(
                [sys.executable, "-m", "pip", "install", "--no-index", "--no-deps", str(tf_wheels[0])],
                check=True,
            )

    # 3. peft 0.22.0 if bundled
    peft_wheels = sorted(root.rglob("peft-0.22.0-*.whl"))
    if peft_wheels:
        subprocess.run(
            [sys.executable, "-m", "pip", "install", "--no-index", "--no-deps", str(peft_wheels[0])],
            check=True,
        )


if __name__ == "__main__":
    install_offline_runtime()

import numpy as np
import pandas as pd
import torch
from peft import LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training, set_peft_model_state_dict
from safetensors.torch import load_file
from scipy import sparse
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.preprocessing import normalize
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    BitsAndBytesConfig,
    Gemma4UnifiedForConditionalGeneration,
    LlamaForSequenceClassification,
    Qwen3ForSequenceClassification,
)
from transformers.modeling_outputs import SequenceClassifierOutput, SequenceClassifierOutputWithPast

# Calibrated individual temperatures (CVOpt 4-model + leak-free std-matched Gemma4 T=1.15)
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
        if dataset_slug in str(cfg_path.parent):
            return cfg_path.parent
        cfg = json.loads(cfg_path.read_text())
        base_name = str(cfg.get("base_model_name_or_path", "")).lower()
        if base_substr and base_substr in base_name:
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


def find_gemma4_base_path(env_key: str = "LOCAL_GEMMA4_DIR") -> Path:
    if override := os.environ.get(env_key):
        return Path(override)
    root = Path("/kaggle/input")
    for cfg_path in sorted(root.rglob("config.json")):
        try:
            cfg = json.loads(cfg_path.read_text())
        except Exception:
            continue
        mtype = str(cfg.get("model_type", "")).lower()
        text_cfg = cfg.get("text_config") or {}
        hidden = text_cfg.get("hidden_size", cfg.get("hidden_size"))
        has_weights = (
            (cfg_path.parent / "model.safetensors").is_file()
            or (cfg_path.parent / "model.safetensors.index.json").is_file()
        )
        if "gemma4" in mtype and hidden == 3840 and has_weights and not cfg.get("quantization_config"):
            return cfg_path.parent
    raise FileNotFoundError("Could not find unquantized Gemma 4 12B base model under /kaggle/input")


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
    z = z.astype(np.float64)
    if W.nnz == 0:
        return z
    w_self = np.where(n_eff > 0, w_sum / np.maximum(n_eff, 1e-12), 1.0)
    denom = w_sum + w_self
    nb_sum = W @ z + w_self[:, None] * z
    mean_nb = nb_sum / np.maximum(denom[:, None], 1e-12)
    return z - alpha[:, None] * mean_nb


def fuse_five_models(
    z_lin_raw: np.ndarray,
    z_deb: np.ndarray,
    z_qwen: np.ndarray,
    z_llama: np.ndarray,
    z_gemma: np.ndarray,
    x_tfidf,
):
    """5-Model T1-v2 fusion: Self-included Adaptive Sim-kNN centering + Recalibrated PoE + Global Sinkhorn."""
    n = len(z_lin_raw)
    W = build_sparse_sim_graph(x_tfidf)
    alpha, w_sum, n_eff = compute_adaptive_alpha(W)

    t_lin = (1.0 - alpha) * T_LIN_RAW + alpha * T_LIN_CENTERED
    zl = center_with_graph_self_included(z_lin_raw, W, alpha, w_sum, n_eff) / t_lin[:, None]
    zd = center_with_graph_self_included(z_deb / T_DEB, W, alpha, w_sum, n_eff)
    zq = center_with_graph_self_included(z_qwen / T_QWEN, W, alpha, w_sum, n_eff)
    zm = center_with_graph_self_included(z_llama / T_LLAMA, W, alpha, w_sum, n_eff)
    zg = center_with_graph_self_included(z_gemma / T_GEMMA, W, alpha, w_sum, n_eff)

    z_fused = POE_SCALE * (W_LIN * zl + W_DEB * zd + W_QWEN * zq + W_LLAMA * zm + W_GEMMA * zg)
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
        "weights": [round(W_LIN, 5), round(W_DEB, 5), round(W_QWEN, 5), round(W_LLAMA, 5), round(W_GEMMA, 5)],
        "qwen_llama_agree": round(float((z_qwen.argmax(1) == z_llama.argmax(1)).mean()), 4) if n > 0 else 0.0,
        "qwen_gemma_agree": round(float((z_qwen.argmax(1) == z_gemma.argmax(1)).mean()), 4) if n > 0 else 0.0,
        "llama_gemma_agree": round(float((z_llama.argmax(1) == z_gemma.argmax(1)).mean()), 4) if n > 0 else 0.0,
    }
    print(f"Adaptive 5-model T1-v2 fusion stats: {json.dumps(stats)}", flush=True)
    return p, stats


def predict_deberta_logits(texts, model_dir: Path, target_classes: list[str]) -> np.ndarray:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.float16 if device.type == "cuda" else torch.float32
    batch_size = DEBERTA_BATCH_SIZE if device.type != "cpu" else 8
    print(f"Loading DeBERTa 120k from {model_dir} on {device} (dtype={dtype}, bs={batch_size})", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(model_dir, use_fast=False, local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(model_dir, dtype=dtype, local_files_only=True)
    model.to(device)
    model.eval()

    id2label = {int(k): v for k, v in model.config.id2label.items()}
    deb_classes = [id2label[i] for i in range(len(id2label))]
    assert set(deb_classes) == set(target_classes), f"Class mismatch: {set(deb_classes)} vs {set(target_classes)}"
    col_perm = [deb_classes.index(c) for c in target_classes]

    order = np.argsort([len(t) for t in texts], kind="stable")
    n = len(texts)
    logits = np.zeros((n, len(target_classes)), dtype=np.float32)

    with torch.inference_mode():
        for start in range(0, n, batch_size):
            idx = order[start : start + batch_size]
            enc = tokenizer(
                [texts[i] for i in idx],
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
    t0 = time.time()
    for start in range(0, len(order), batch_size):
        rows = order[start : start + batch_size]
        batch = collate_llm([features[i] for i in rows], tokenizer)
        logits[rows] = batch_llm_logits(model, batch, dtype).detach().numpy()
        if (start // batch_size + 1) % 25 == 0 or start + batch_size >= len(order):
            done = min(start + batch_size, len(order))
            print(f"{label} progress: {done}/{len(order)} ({done / max(time.time() - t0, 1e-3):.1f} rows/s)", flush=True)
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
        assert set(adapter_classes) == set(target_classes), f"{label} class mismatch"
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


class Gemma4MeanClassifier(torch.nn.Module):
    def __init__(self, backbone, labels):
        super().__init__()
        self.model = backbone
        self.config = backbone.config
        self.config.num_labels = len(labels)
        self.config.id2label = dict(enumerate(labels))
        self.config.label2id = {label: index for index, label in enumerate(labels)}
        self.score = torch.nn.Linear(self.config.hidden_size, len(labels), bias=False, device="cuda")

    def forward(self, input_ids, attention_mask, labels=None):
        hidden = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            use_cache=False,
        ).last_hidden_state
        mask = attention_mask.unsqueeze(-1).bool()
        pooled = hidden.masked_fill(~mask, 0).sum(dim=1, dtype=torch.float32)
        pooled = pooled / mask.sum(dim=1).clamp_min(1)
        logits = self.score(pooled).float()
        return SequenceClassifierOutput(loss=None, logits=logits)


def place_gemma4_bf16_cpu_embeddings(backbone: torch.nn.Module):
    emb_modules = []
    emb_bytes = 0
    for name, mod in backbone.named_modules():
        if isinstance(mod, torch.nn.Embedding):
            emb_modules.append((name, mod))
            emb_bytes += sum(p.numel() * p.element_size() for p in mod.parameters(recurse=False))
    emb_set = {mod for _, mod in emb_modules}

    for _, mod in backbone.named_modules():
        if mod in emb_set:
            continue
        for pname, p in list(mod._parameters.items()):
            if p is not None and p.device.type != "cuda":
                mod._parameters[pname] = torch.nn.Parameter(p.data.to("cuda:0"), requires_grad=False)
        for bname, b in list(mod._buffers.items()):
            if b is not None and b.device.type != "cuda":
                mod._buffers[bname] = b.to("cuda:0")

    for name, mod in emb_modules:
        orig_forward = mod.forward

        def make_wrapped(fn):
            def wrapped(self, input_ids, *args, **kwargs):
                return fn(input_ids.to("cpu"), *args, **kwargs).to("cuda:0", non_blocking=True)
            return wrapped

        mod.forward = types.MethodType(make_wrapped(orig_forward), mod)
        print(f"Gemma4 kept embedding on CPU: {name} ({tuple(mod.weight.shape)})", flush=True)

    torch.cuda.empty_cache()
    print(
        f"Gemma4 pure BF16 placed on CUDA with CPU embeddings "
        f"(saved={emb_bytes / 2**30:.2f} GiB, alloc={torch.cuda.memory_allocated() / 2**30:.2f} GiB)",
        flush=True,
    )


def predict_gemma4_logits(
    texts,
    target_classes: list[str],
    adapter_folder: Path,
    model_dir: Path,
    label: str = "Gemma4-12B-FinalE2",
) -> np.ndarray:
    metadata = json.loads((adapter_folder / "pooling.json").read_text())
    if metadata.get("pooling") != "mean":
        raise ValueError(f"{label} requires a mean-pooling adapter")
    adapter_classes = json.loads((adapter_folder / "labels.json").read_text())
    assert set(adapter_classes) == set(target_classes), f"{label} class mismatch"

    vram_gib = torch.cuda.get_device_properties(0).total_memory / 2**30
    bf16_ok = torch.cuda.is_bf16_supported()
    compute_dtype = torch.bfloat16 if bf16_ok else torch.float16
    print(
        f"Loading {label} from {model_dir} on {torch.cuda.get_device_name(0)} "
        f"(VRAM={vram_gib:.1f} GiB, bf16={bf16_ok})",
        flush=True,
    )

    tokenizer = AutoTokenizer.from_pretrained(model_dir, use_fast=True, local_files_only=True)
    tokenizer.pad_token = tokenizer.pad_token or tokenizer.eos_token
    tokenizer.padding_side = "right"

    if vram_gib >= 32.0 and bf16_ok:
        base = Gemma4UnifiedForConditionalGeneration.from_pretrained(
            model_dir, dtype=torch.bfloat16, attn_implementation="sdpa",
            device_map={"": 0}, local_files_only=True,
        )
        backbone = base.model.language_model
        backbone.requires_grad_(False)
        del base
        gc.collect()
        batch_size = 16
    elif vram_gib >= 20.0 and bf16_ok:
        base = Gemma4UnifiedForConditionalGeneration.from_pretrained(
            model_dir, dtype=torch.bfloat16, attn_implementation="sdpa",
            device_map={"": "cpu"}, local_files_only=True,
        )
        backbone = base.model.language_model
        backbone.requires_grad_(False)
        del base
        gc.collect()
        place_gemma4_bf16_cpu_embeddings(backbone)
        batch_size = 4
    else:
        # 16 GB T4 / P100: 4-bit NF4 (~7.5 GB VRAM)
        base = Gemma4UnifiedForConditionalGeneration.from_pretrained(
            model_dir,
            dtype=compute_dtype,
            attn_implementation="sdpa",
            device_map={"": 0},
            local_files_only=True,
            quantization_config=BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=compute_dtype,
            ),
        )
        backbone = base.model.language_model
        backbone.requires_grad_(False)
        del base
        gc.collect()
        torch.cuda.empty_cache()
        batch_size = 4
        print(
            f"{label} loaded in 4-bit NF4 (compute_dtype={compute_dtype}, "
            f"alloc={torch.cuda.memory_allocated() / 2**30:.2f} GiB)",
            flush=True,
        )

    classifier = Gemma4MeanClassifier(backbone, adapter_classes)
    model = get_peft_model(classifier, LoraConfig(
        r=16, lora_alpha=32, lora_dropout=0.0, bias="none",
        modules_to_save=["score"],
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    ))
    state_dict = load_file(str(adapter_folder / "adapter_model.safetensors"), device="cpu")
    expected_norm = float(state_dict["base_model.model.score.weight"].float().norm())
    incompat = set_peft_model_state_dict(model, state_dict, adapter_name="default")
    if incompat.unexpected_keys:
        raise RuntimeError(f"Unexpected Gemma4 adapter keys: {incompat.unexpected_keys[:5]}")
    for name, p in model.named_parameters():
        if ("lora_" in name or "score" in name) and p.device.type != "cuda":
            p.data = p.data.to("cuda:0")
    actual_norm = float(model.base_model.model.score.modules_to_save["default"].weight.detach().float().norm())
    if abs(actual_norm - expected_norm) > 1e-3:
        raise RuntimeError(f"Gemma4 score norm mismatch: actual={actual_norm}, expected={expected_norm}")
    print(f"Loaded {label} adapter cleanly (score_norm={actual_norm:.6f}, bs={batch_size})", flush=True)

    features = encode_llm(texts, tokenizer, label=label)
    raw_logits = predict_llm_batches(model, features, tokenizer, batch_size=batch_size, dtype=compute_dtype, label=label)

    del model, classifier, backbone, state_dict
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    col_perm = [adapter_classes.index(c) for c in target_classes]
    return raw_logits[:, col_perm]


def main():
    if torch.cuda.is_available():
        print(
            f"CUDA devices={torch.cuda.device_count()} gpu0={torch.cuda.get_device_name(0)} "
            f"vram_gib={torch.cuda.get_device_properties(0).total_memory / 2**30:.1f} "
            f"bf16={torch.cuda.is_bf16_supported()}",
            flush=True,
        )

    test_path = find_input_file("test.csv", env_dir_key="LOCAL_TEST_CSV")
    vocab_path = find_input_file("vocab.json", env_dir_key="LOCAL_LINEAR_DIR")
    weights_path = find_input_file("portable_model.npz", env_dir_key="LOCAL_LINEAR_DIR")
    deberta_dir = find_input_file("model.safetensors", env_dir_key="LOCAL_DEBERTA_DIR").parent
    qwen_adapter_dir = find_adapter_dir("name-that-llm-carrot-mean-s9250", "qwen", "LOCAL_QWEN_ADAPTERS")
    llama_adapter_dir = find_adapter_dir("name-that-llm-llama31-mean-s6750", "llama", "LOCAL_LLAMA_ADAPTERS")
    gemma_adapter_dir = find_adapter_dir("name-that-llm-gemma4-12b-finale2", "gemma", "LOCAL_GEMMA4_ADAPTERS")
    qwen_base_dir = find_llm_base_path("qwen3", 4096, 36, "LOCAL_QWEN_DIR")
    llama_base_dir = find_llm_base_path("llama", 4096, 32, "LOCAL_LLAMA_DIR")
    gemma_base_dir = find_gemma4_base_path("LOCAL_GEMMA4_DIR")

    test = pd.read_csv(test_path, dtype=str, keep_default_na=False, na_filter=False)
    if test.empty or not test.id.is_unique:
        raise ValueError("Expected nonempty test data with unique IDs")
    texts = test.text.tolist()
    print(f"Loaded test set: {len(texts)} rows", flush=True)

    vocab = json.loads(vocab_path.read_text(encoding="utf-8"))
    with np.load(weights_path) as weights:
        classes = [str(c) for c in weights["classes"]]

    # 1. DeBERTa 120k
    z_deb = predict_deberta_logits(texts, deberta_dir, classes)
    print(f"DeBERTa 120k logits: shape={z_deb.shape}, std={z_deb.std():.3f}", flush=True)

    # 2. Qwen3-8B Carrot Mean S9250
    z_qwen = predict_mean_qlora_logits(
        texts, classes, qwen_adapter_dir, qwen_base_dir, Qwen3ForMeanSequenceClassification, "Qwen3-S9250"
    )
    print(f"Qwen3-S9250 logits: shape={z_qwen.shape}, std={z_qwen.std():.3f}", flush=True)

    # 3. Meta-Llama-3.1-8B Carrot Mean S6750
    z_llama = predict_mean_qlora_logits(
        texts, classes, llama_adapter_dir, llama_base_dir, LlamaForMeanSequenceClassification, "Llama31-S6750"
    )
    print(f"Llama31-S6750 logits: shape={z_llama.shape}, std={z_llama.std():.3f}", flush=True)

    # 4. Gemma 4 12B LoRA Masked Mean FinalE2
    z_gemma = predict_gemma4_logits(texts, classes, gemma_adapter_dir, gemma_base_dir, "Gemma4-12B-FinalE2")
    print(f"Gemma4-12B-FinalE2 logits: shape={z_gemma.shape}, std={z_gemma.std():.3f}", flush=True)

    # 5. TF-IDF Linear 120k raw logits
    with np.load(weights_path) as weights:
        x_tfidf = build_tfidf(
            texts,
            vocab["char_vocab"],
            vocab["word_vocab"],
            weights["char_idf"],
            weights["word_idf"],
        )
        z_lin_raw = (x_tfidf @ weights["coef"].T + weights["intercept"]).astype(np.float64)
    print(f"Linear raw logits: shape={z_lin_raw.shape}, std={z_lin_raw.std():.3f}", flush=True)

    # 6. 5-Model CVOpt + Gemma4 T1-v2 fusion
    probs, _ = fuse_five_models(z_lin_raw, z_deb, z_qwen, z_llama, z_gemma, x_tfidf)
    if not np.isfinite(probs).all():
        raise ValueError("Non-finite fused probabilities")

    preds = np.asarray(classes)[probs.argmax(axis=1)]
    output = Path(os.environ.get("LOCAL_OUTPUT_PARQUET", "/kaggle/working/submission.parquet"))
    output.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"id": test.id, "model": preds}).to_parquet(output, index=False)
    print(f"Wrote {len(test)} predictions to {output}", flush=True)


if __name__ == "__main__":
    main()
