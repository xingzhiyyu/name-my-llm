"""AB01. ModernBERT-large S2 E6 only. T1-v2 uses text similarity and global class balancing."""
import gc
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.preprocessing import normalize

TEMPERATURE = 3.6691
TAU_SIM = 0.175
TOP_K = 20
ALPHA_MAX = 1.0
SHRINK_M0 = 2.0
SINKHORN_ITERS = 30
MBERT_MAX_LEN = 512
MBERT_BATCH_SIZE = 16
SIM_BLOCK_SIZE = 512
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


def predict_modernbert_logits(texts, model_dir: Path, target_classes: list[str]) -> np.ndarray:
    """FP32 SDPA inference for ModernBERT-large (395M, ~2.2 GiB VRAM on T4, zero FP16 overflow risk)."""
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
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


def postprocess(logits, texts, features):
    # Only vocabulary and inverse document frequencies are used, never classifier weights.
    vocab = json.loads((features / "vocab.json").read_text())
    with np.load(features / "portable_model.npz") as data:
        x = build_tfidf(texts, vocab["char_vocab"], vocab["word_vocab"],
                        data["char_idf"], data["word_idf"])
    graph = build_sparse_sim_graph(x)
    centered = center_with_graph_self_included(
        logits.astype(np.float64) / TEMPERATURE, graph, *compute_adaptive_alpha(graph))
    return sinkhorn(softmax(centered))


def main():
    root = Path("/kaggle/input")
    model_dir = next(root.rglob("name-that-llm-modernbert-large-s2e6"))
    features = next(root.rglob("portable_model.npz")).parent
    test = pd.read_csv(next(root.rglob("test.csv")), dtype=str, keep_default_na=False)
    labels = json.loads((model_dir / "labels.json").read_text())
    assert len(set(labels)) == len(labels) == 18 and test.id.is_unique and len(test)
    texts = test.text.tolist()
    logits = predict_modernbert_logits(texts, model_dir, labels)
    probs = postprocess(logits, texts, features)
    assert probs.shape == (len(test), 18) and np.isfinite(probs).all()
    assert np.allclose(probs.sum(axis=1), 1)
    sub = pd.DataFrame({"id": test.id, "model": np.asarray(labels)[probs.argmax(1)]})
    sub.to_parquet("submission.parquet", index=False)
    assert pd.read_parquet("submission.parquet").equals(sub)
    print("AB01 submitted rows", len(sub), flush=True)


if __name__ == "__main__":
    main()
