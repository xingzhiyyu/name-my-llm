"""Kaggle inference script for Name That LLM:
Temp-calibrated PoE + Unsupervised Sinkhorn blend of:
  1) TF-IDF + K-Means centering (alpha=1.0) Linear 120k
  2) DeBERTa-v3-base fine-tuned on 120k Open Pool + official train
"""
import gc
import json
import os
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from scipy import sparse
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.preprocessing import normalize
from transformers import AutoModelForSequenceClassification, AutoTokenizer

T_LIN = 0.4275
T_DEB = 1.2099
W_DEB = 0.60
SINKHORN_ITERS = 30
SINKHORN_MIN_ROWS = 100
DEBERTA_MAX_LEN = 512
DEBERTA_BATCH_SIZE = 24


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


def predict_linear_logits(x, coef, intercept, alpha):
    raw_scores = x @ coef.T
    if x.shape[0] <= 30:
        return raw_scores + intercept

    norm = np.asarray(x.multiply(x).sum(axis=1)).ravel()
    rows = np.arange(x.shape[0])
    best_inertia = float("inf")
    correction = None
    for seed in (42, 43, 44):
        rng = np.random.default_rng(seed)
        centers = x[rng.choice(len(rows), 30, replace=False)].toarray()
        previous = None
        for _ in range(60):
            distances = norm[:, None] + (centers ** 2).sum(1) - 2 * (x @ centers.T)
            labels = distances.argmin(axis=1)
            if np.array_equal(labels, previous):
                break
            previous = labels
            membership = sparse.csr_matrix(
                (np.ones(len(rows), dtype=np.float32), (labels, rows)), shape=(30, len(rows))
            )
            counts = np.bincount(labels, minlength=30)
            used = counts > 0
            centers[used] = (membership @ x).toarray()[used] / counts[used, None]
        distances = norm[:, None] + (centers ** 2).sum(1) - 2 * (x @ centers.T)
        labels = distances.argmin(axis=1)
        inertia = distances[rows, labels].sum()
        if inertia < best_inertia:
            best_inertia = inertia
            correction = (centers @ coef.T)[labels]
    return raw_scores - alpha * correction + intercept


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
        model_dir, torch_dtype=dtype, local_files_only=True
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

    return logits


def predict_blend(texts, vocab_path: Path, npz_path: Path, deberta_dir: Path):
    """Return aligned class names and the existing blend's probabilities."""
    vocab = json.loads(vocab_path.read_text(encoding="utf-8"))
    with np.load(npz_path) as weights:
        classes = [str(c) for c in weights["classes"]]

    # Run DeBERTa first and free memory before TF-IDF/BLAS operations
    z_deb = predict_deberta_logits(texts, deberta_dir, classes)
    gc.collect()
    print(f"DeBERTa 120k logits computed: shape={z_deb.shape}, std={z_deb.std():.3f}", flush=True)

    with np.load(npz_path) as weights:
        x = build_tfidf(
            texts,
            vocab["char_vocab"],
            vocab["word_vocab"],
            weights["char_idf"],
            weights["word_idf"],
        )
        z_lin = predict_linear_logits(x, weights["coef"], weights["intercept"], vocab["alpha"])
    print(f"Linear logits computed: shape={z_lin.shape}, std={z_lin.std():.3f}", flush=True)

    p_lin = softmax(z_lin / T_LIN)
    p_deb = softmax(z_deb / T_DEB)
    log_poe = W_DEB * np.log(np.clip(p_deb, 1e-12, 1.0)) + (1.0 - W_DEB) * np.log(np.clip(p_lin, 1e-12, 1.0))
    p_blend = softmax(log_poe)

    if len(texts) >= SINKHORN_MIN_ROWS:
        p_final = sinkhorn(p_blend, n_iter=SINKHORN_ITERS)
        print(f"Applied unsupervised Sinkhorn ({SINKHORN_ITERS} iters) on {len(texts)} rows", flush=True)
    else:
        p_final = p_blend
        print(f"Skipped Sinkhorn because n={len(texts)} < {SINKHORN_MIN_ROWS}", flush=True)

    return classes, p_final


def main():
    test_path = find_input_file("test.csv", env_dir_key="LOCAL_TEST_CSV")
    vocab_path = find_input_file("vocab.json", env_dir_key="LOCAL_LINEAR_DIR")
    npz_path = find_input_file("portable_model.npz", env_dir_key="LOCAL_LINEAR_DIR")
    deberta_dir = find_input_file("model.safetensors", env_dir_key="LOCAL_DEBERTA_DIR").parent

    test = pd.read_csv(test_path, dtype={"id": str})
    texts = test["text"].fillna("").tolist()
    print(f"Loaded {len(test)} test rows from {test_path}", flush=True)

    classes, p_final = predict_blend(texts, vocab_path, npz_path, deberta_dir)

    preds = np.asarray(classes)[p_final.argmax(axis=1)]
    assert test["id"].is_unique and len(preds) == len(test)

    output = Path(os.environ.get("LOCAL_OUTPUT_PARQUET", "/kaggle/working/submission.parquet"))
    output.parent.mkdir(parents=True, exist_ok=True)
    sub = pd.DataFrame({"id": test["id"], "model": preds})
    sub.to_parquet(output, index=False)
    print(f"Wrote {len(sub)} predictions to {output}", flush=True)
    print("Predicted class counts:\n", sub["model"].value_counts().sort_index().to_string(), flush=True)


if __name__ == "__main__":
    main()
