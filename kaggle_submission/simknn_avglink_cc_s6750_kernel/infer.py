"""Kaggle inference script for Name That LLM (T5-v2: SimKNN + Anti-Percolation AvgLink CC-Sinkhorn):
Upgrades T5 (59638030) by replacing single-linkage skipping of >24-row components
with recursive sparse-threshold + average-linkage hierarchical splitting.
On full 2,699-row train.csv (150 prompts), this raises pure-cluster CC-Sinkhorn coverage
from 42.7% to >92% (>99.5% row purity) while keeping zero prompt_id usage and N-invariance.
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
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.sparse import csgraph
from scipy.spatial.distance import squareform
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.preprocessing import normalize
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    BitsAndBytesConfig,
    Qwen3ForSequenceClassification,
)
from transformers.modeling_outputs import SequenceClassifierOutputWithPast

# Exact same calibrated temperatures & weights as T1 (59643587) & T5 (59638030) for clean A/B
T_LIN_RAW = 0.6490
T_LIN_CENTERED = 0.4116
T_DEB = 1.2403
T_QWEN = 1.2325

W_LIN = 0.20
W_DEB = 0.25
W_QWEN = 0.55

# Adaptive text-only TF-IDF similarity graph parameters (zero prompt_id, N-invariant)
TAU_SIM = 0.175
TOP_K = 20
ALPHA_MAX = 1.0
SHRINK_M0 = 2.0

# Global & Anti-Percolation Average-Linkage CC-Sinkhorn parameters
SINKHORN_ITERS = 30
SINKHORN_MIN_ROWS = 100
TAU_CC = 0.185
SPLIT_TAU_INIT = 0.175
SPLIT_TAU_STEP = 0.025
SPLIT_TAU_MAX = 0.36
MAX_DENSE_SPLIT = 1200
CC_MIN_SIZE = 12
CC_MAX_SIZE = 24
CC_MIN_MEAN_SIM = TAU_CC * 0.85
CC_LOCAL_ITERS = 15
CC_BETA = 0.80

DEBERTA_MAX_LEN = 512
DEBERTA_BATCH_SIZE = 24
QWEN_BATCH_SIZE = 8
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
        root / "name-that-llm-carrot-mean-s6750" / filename,
        root / "datasets" / "xingzhiyu111" / "name-that-llm-carrot-mean-s6750" / filename,
    ]
    for path in direct_candidates:
        if path.exists():
            return path
    matches = sorted(root.rglob(filename))
    if not matches:
        raise FileNotFoundError(f"Could not find {filename} under {root}")
    return matches[0]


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


def build_sparse_sim_graphs(
    x_tfidf,
    tau_sim: float = TAU_SIM,
    top_k: int = TOP_K,
    tau_cc: float = TAU_CC,
    block_size: int = SIM_BLOCK_SIZE,
):
    """Build sparse similarity-weighted kNN graph W and thresholded CC graph S_cc in chunks."""
    n = x_tfidf.shape[0]
    if n <= 1:
        empty = sparse.csr_matrix((n, n), dtype=np.float64)
        return empty, empty

    x_unit = normalize(x_tfidf.astype(np.float32), norm="l2", copy=True)
    x_unit_t = x_unit.T.tocsc()

    w_rows, w_cols, w_vals = [], [], []
    cc_rows, cc_cols, cc_vals = [], [], []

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

            cc_cand = np.flatnonzero(row >= tau_cc)
            if cc_cand.size > 0:
                cc_rows.append(np.full(cc_cand.size, global_i, dtype=np.int32))
                cc_cols.append(cc_cand.astype(np.int32))
                cc_vals.append(row[cc_cand])

    if w_rows:
        W = sparse.csr_matrix(
            (np.concatenate(w_vals), (np.concatenate(w_rows), np.concatenate(w_cols))),
            shape=(n, n),
            dtype=np.float64,
        )
    else:
        W = sparse.csr_matrix((n, n), dtype=np.float64)

    if cc_rows:
        S_cc = sparse.csr_matrix(
            (np.concatenate(cc_vals), (np.concatenate(cc_rows), np.concatenate(cc_cols))),
            shape=(n, n),
            dtype=np.float64,
        )
    else:
        S_cc = sparse.csr_matrix((n, n), dtype=np.float64)

    return W, S_cc


def compute_adaptive_alpha(W: sparse.csr_matrix, alpha_max: float = ALPHA_MAX, m0: float = SHRINK_M0):
    w_sum = np.asarray(W.sum(axis=1)).ravel()
    w_sq = np.asarray(W.multiply(W).sum(axis=1)).ravel()
    n_eff = np.where(w_sq > 0, (w_sum ** 2) / np.maximum(w_sq, 1e-12), 0.0)
    alpha = alpha_max * (n_eff / (n_eff + m0))
    return alpha, w_sum, n_eff


def center_with_graph(z: np.ndarray, W: sparse.csr_matrix, alpha: np.ndarray, w_sum: np.ndarray) -> np.ndarray:
    z = z.astype(np.float64)
    if W.nnz == 0:
        return z
    nb_sum = W @ z
    mean_nb = np.where(w_sum[:, None] > 0, nb_sum / np.maximum(w_sum[:, None], 1e-12), 0.0)
    return z - alpha[:, None] * mean_nb


def extract_avglink_cohesive_clusters(
    x_tfidf,
    S_cc: sparse.csr_matrix,
    max_dense_split: int = MAX_DENSE_SPLIT,
):
    """Extract cohesive clusters of size [CC_MIN_SIZE, CC_MAX_SIZE] without single-linkage percolation.

    - Components already in [CC_MIN_SIZE, CC_MAX_SIZE] go straight to the cohesion gate.
    - Percolated components > max_dense_split are first broken sparsely by raising the mutual-edge threshold.
    - Components in (CC_MAX_SIZE, max_dense_split] are cleanly split via average-linkage hierarchical clustering.
    """
    n = x_tfidf.shape[0]
    if n < CC_MIN_SIZE or S_cc.nnz == 0:
        return [], 0

    S_mutual = S_cc.minimum(S_cc.T).tocsr()
    S_mutual.eliminate_zeros()
    if S_mutual.nnz == 0:
        return [], 0

    x_unit = normalize(x_tfidf.astype(np.float32), norm="l2", copy=True)
    n_cc, labels = csgraph.connected_components(S_mutual > 0, directed=False)

    clusters = []
    percolated_input_rows = 0

    def check_and_add(idx: np.ndarray):
        sz = idx.size
        if not (CC_MIN_SIZE <= sz <= CC_MAX_SIZE):
            return
        sub = (x_unit[idx] @ x_unit[idx].T).toarray().astype(np.float64)
        np.fill_diagonal(sub, 0.0)
        mean_sim = float(sub.sum()) / (sz * (sz - 1))
        if mean_sim >= CC_MIN_MEAN_SIM:
            clusters.append(idx)

    def split_sparse_mega(idx: np.ndarray, edge_tau: float):
        sz = idx.size
        if sz < CC_MIN_SIZE:
            return
        if sz <= CC_MAX_SIZE:
            check_and_add(idx)
            return
        if sz <= max_dense_split:
            split_avglink(idx, SPLIT_TAU_INIT)
            return
        if edge_tau > SPLIT_TAU_MAX:
            return
        sub_mat = S_mutual[idx][:, idx]
        sub_adj = (sub_mat >= edge_tau).astype(np.int32)
        k_sub, lbl_sub = csgraph.connected_components(sub_adj, directed=False)
        if k_sub == 1:
            split_sparse_mega(idx, edge_tau + SPLIT_TAU_STEP)
            return
        for k in range(k_sub):
            part = idx[lbl_sub == k]
            if part.size < CC_MIN_SIZE:
                continue
            if part.size <= CC_MAX_SIZE:
                check_and_add(part)
            elif part.size <= max_dense_split:
                split_avglink(part, SPLIT_TAU_INIT)
            else:
                split_sparse_mega(part, edge_tau + SPLIT_TAU_STEP)

    def split_avglink(idx: np.ndarray, cur_tau: float):
        sz = idx.size
        if sz < CC_MIN_SIZE:
            return
        if sz <= CC_MAX_SIZE:
            check_and_add(idx)
            return
        sub_s = (x_unit[idx] @ x_unit[idx].T).toarray().astype(np.float64)
        np.fill_diagonal(sub_s, 1.0)
        dist = np.clip(1.0 - sub_s, 0.0, 1.0)
        dist = 0.5 * (dist + dist.T)
        np.fill_diagonal(dist, 0.0)
        Z = linkage(squareform(dist, checks=False), method="average")
        sub_labels = fcluster(Z, t=1.0 - cur_tau, criterion="distance")
        uniq = np.unique(sub_labels)
        if len(uniq) == 1:
            if cur_tau + SPLIT_TAU_STEP <= SPLIT_TAU_MAX:
                split_avglink(idx, cur_tau + SPLIT_TAU_STEP)
            return
        for u in uniq:
            part = idx[sub_labels == u]
            if part.size < CC_MIN_SIZE:
                continue
            if part.size > CC_MAX_SIZE:
                if cur_tau + SPLIT_TAU_STEP <= SPLIT_TAU_MAX:
                    split_avglink(part, cur_tau + SPLIT_TAU_STEP)
            else:
                check_and_add(part)

    for c in range(n_cc):
        idx = np.flatnonzero(labels == c)
        if idx.size < CC_MIN_SIZE:
            continue
        if idx.size <= CC_MAX_SIZE:
            check_and_add(idx)
        else:
            percolated_input_rows += int(idx.size)
            if idx.size <= max_dense_split:
                split_avglink(idx, SPLIT_TAU_INIT)
            else:
                split_sparse_mega(idx, TAU_CC + SPLIT_TAU_STEP)

    return clusters, percolated_input_rows


def apply_avglink_cc_sinkhorn(p_glob: np.ndarray, x_tfidf, S_cc: sparse.csr_matrix):
    clusters, percolated_rows = extract_avglink_cohesive_clusters(x_tfidf, S_cc)
    if not clusters:
        return p_glob, 0, 0, percolated_rows
    p_out = p_glob.copy()
    applied_rows = 0
    for idx in clusters:
        p_loc = sinkhorn(p_glob[idx], n_iter=CC_LOCAL_ITERS)
        p_out[idx] = (1.0 - CC_BETA) * p_glob[idx] + CC_BETA * p_loc
        applied_rows += int(idx.size)
    p_out /= p_out.sum(axis=1, keepdims=True)
    return p_out, applied_rows, len(clusters), percolated_rows


def fuse_three_models(z_lin_raw: np.ndarray, z_deb: np.ndarray, z_qwen: np.ndarray, x_tfidf):
    """T5-v2 fusion: Adaptive Sim-kNN centering + PoE + Global & Anti-Percolation AvgLink CC-Sinkhorn."""
    n = len(z_lin_raw)
    W, S_cc = build_sparse_sim_graphs(x_tfidf)
    alpha, w_sum, n_eff = compute_adaptive_alpha(W)

    t_lin = (1.0 - alpha) * T_LIN_RAW + alpha * T_LIN_CENTERED
    zl = center_with_graph(z_lin_raw, W, alpha, w_sum) / t_lin[:, None]
    zd = center_with_graph(z_deb / T_DEB, W, alpha, w_sum)
    zq = center_with_graph(z_qwen / T_QWEN, W, alpha, w_sum)

    z_fused = W_LIN * zl + W_DEB * zd + W_QWEN * zq
    p = softmax(z_fused)

    if n >= SINKHORN_MIN_ROWS:
        p = sinkhorn(p, n_iter=SINKHORN_ITERS)
        print(f"Applied global Sinkhorn ({SINKHORN_ITERS} iters) on {n} rows", flush=True)
    else:
        print(f"Skipped global Sinkhorn because n={n} < {SINKHORN_MIN_ROWS}", flush=True)

    p, cc_rows, cc_clusters, perc_rows = apply_avglink_cc_sinkhorn(p, x_tfidf, S_cc)
    stats = {
        "n": n,
        "rows_with_sim_neighbors": int((n_eff > 0).sum()),
        "mean_n_eff": float(n_eff.mean()) if n > 0 else 0.0,
        "mean_alpha": float(alpha.mean()) if n > 0 else 0.0,
        "percolated_rows_split": perc_rows,
        "cc_clusters_applied": cc_clusters,
        "cc_rows_applied": cc_rows,
    }
    print(f"Adaptive T5-v2 fusion stats: {json.dumps(stats)}", flush=True)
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


def encode_qwen(texts, tokenizer):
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
    print(f"Tokenized {len(features)} rows for Qwen, truncated {truncated}", flush=True)
    return features


def collate_qwen(examples, tokenizer):
    features = [{"input_ids": example["input_ids"]} for example in examples]
    return tokenizer.pad(features, padding=True, pad_to_multiple_of=8, return_tensors="pt")


@torch.inference_mode()
def batch_qwen_logits(model, batch, dtype):
    with torch.autocast("cuda", dtype=dtype):
        return model(**{name: tensor.to("cuda") for name, tensor in batch.items()}).logits.float().cpu()


def predict_qwen_batches(model, features, tokenizer, batch_size, dtype):
    model.eval()
    lengths = np.array([len(example["input_ids"]) for example in features])
    order = np.argsort(lengths, kind="stable")
    logits = np.empty((len(features), model.config.num_labels), dtype=np.float32)
    for start in range(0, len(order), batch_size):
        rows = order[start : start + batch_size]
        batch = collate_qwen([features[i] for i in rows], tokenizer)
        logits[rows] = batch_qwen_logits(model, batch, dtype).detach().numpy()
        if (start // batch_size + 1) % 25 == 0 or start + batch_size >= len(order):
            print(f"Qwen progress: {min(start + batch_size, len(order))}/{len(order)}", flush=True)
    if not np.isfinite(logits).all():
        raise ValueError("Non-finite Qwen inference logits")
    return logits


def qwen_base_path() -> Path:
    if override := os.environ.get("LOCAL_QWEN_DIR"):
        return Path(override)
    for index in Path("/kaggle/input").rglob("model.safetensors.index.json"):
        config_file = index.parent / "config.json"
        if config_file.is_file():
            config = json.loads(config_file.read_text())
            if (
                config.get("model_type") == "qwen3"
                and config.get("hidden_size") == 4096
                and config.get("num_hidden_layers") == 36
                and not config.get("quantization_config")
            ):
                return index.parent
    raise FileNotFoundError("Unquantized Qwen3-8B Kaggle model source")


class Qwen3ForMeanSequenceClassification(Qwen3ForSequenceClassification):
    use_mean_pooling = True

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
        if not self.use_mean_pooling:
            return super().forward(
                input_ids=input_ids,
                attention_mask=attention_mask,
                position_ids=position_ids,
                past_key_values=past_key_values,
                inputs_embeds=inputs_embeds,
                labels=labels,
                use_cache=use_cache,
                **kwargs,
            )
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


def predict_carrot_mean_logits(texts, target_classes: list[str], adapter_folder: Path) -> np.ndarray:
    metadata = json.loads((adapter_folder / "pooling.json").read_text())
    if metadata.get("pooling") != "mean":
        raise ValueError("The Carrot classifier requires a mean-pooling adapter")

    qwen_classes = sorted(target_classes)
    model_dir = qwen_base_path()
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    tokenizer = AutoTokenizer.from_pretrained(model_dir, use_fast=True, local_files_only=True)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    model = Qwen3ForMeanSequenceClassification.from_pretrained(
        model_dir,
        num_labels=len(qwen_classes),
        id2label=dict(enumerate(qwen_classes)),
        label2id={label: idx for idx, label in enumerate(qwen_classes)},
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
    model = PeftModel.from_pretrained(model, adapter_folder, adapter_name="carrot")
    print(f"Loaded Carrot mean adapter from {adapter_folder}", flush=True)

    features = encode_qwen(texts, tokenizer)
    raw_logits = predict_qwen_batches(model, features, tokenizer, batch_size=QWEN_BATCH_SIZE, dtype=dtype)
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    col_perm = [qwen_classes.index(c) for c in target_classes]
    return raw_logits[:, col_perm]


def main():
    test_path = find_input_file("test.csv", env_dir_key="LOCAL_TEST_CSV")
    vocab_path = find_input_file("vocab.json", env_dir_key="LOCAL_LINEAR_DIR")
    weights_path = find_input_file("portable_model.npz", env_dir_key="LOCAL_LINEAR_DIR")
    deberta_dir = find_input_file("model.safetensors", env_dir_key="LOCAL_DEBERTA_DIR").parent
    adapter_dir = find_input_file("pooling.json", env_dir_key="LOCAL_QWEN_ADAPTERS").parent

    test = pd.read_csv(test_path, dtype=str, keep_default_na=False, na_filter=False)
    if test.empty or not test.id.is_unique:
        raise ValueError("Expected nonempty test data with unique IDs")
    texts = test.text.tolist()
    print(f"Loaded test set: {len(texts)} rows", flush=True)

    vocab = json.loads(vocab_path.read_text(encoding="utf-8"))
    with np.load(weights_path) as weights:
        classes = [str(c) for c in weights["classes"]]

    z_deb = predict_deberta_logits(texts, deberta_dir, classes)
    print(f"DeBERTa 120k logits computed: shape={z_deb.shape}, std={z_deb.std():.3f}", flush=True)

    z_qwen = predict_carrot_mean_logits(texts, classes, adapter_dir)
    print(f"Qwen3 Carrot Mean S6750 logits computed: shape={z_qwen.shape}, std={z_qwen.std():.3f}", flush=True)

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

    probs, _ = fuse_three_models(z_lin_raw, z_deb, z_qwen, x_tfidf)
    if not np.isfinite(probs).all():
        raise ValueError("Non-finite fused probabilities")

    preds = np.asarray(classes)[probs.argmax(axis=1)]
    output = Path(os.environ.get("LOCAL_OUTPUT_PARQUET", "/kaggle/working/submission.parquet"))
    output.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"id": test.id, "model": preds}).to_parquet(output, index=False)
    print(f"Wrote {len(test)} predictions to {output}", flush=True)


if __name__ == "__main__":
    main()
