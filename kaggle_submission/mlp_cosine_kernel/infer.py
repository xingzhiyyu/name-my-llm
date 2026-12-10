"""Kaggle inference script for Name That LLM (TF-IDF + K-Means centering alpha=1.0, Open Pool 120k MLP)."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import sparse
from threadpoolctl import threadpool_limits
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.preprocessing import normalize


def find_input_file(filename: str) -> Path:
    root = Path("/kaggle/input")
    direct_candidates = [
        root / "name-that-llm" / filename,
        root / "competitions" / "name-that-llm" / filename,
        root / "name-that-llm-mlp-cosine-weights" / filename,
        root / "datasets" / "xingzhiyu111" / "name-that-llm-mlp-cosine-weights" / filename,
    ]
    for path in direct_candidates:
        if path.exists():
            return path
    matches = sorted(root.rglob(filename))
    if not matches:
        raise FileNotFoundError(f"Could not find {filename} under {root}")
    return matches[0]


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


def predict_scores(x, coef, intercept, alpha):
    raw_scores = x @ coef.T
    if x.shape[0] <= 30:
        return raw_scores + intercept

    # Match the remote three-start Lloyd clustering using CPU sparse operations.
    norm = np.asarray(x.multiply(x).sum(axis=1)).ravel()
    rows = np.arange(x.shape[0])
    best_inertia = float("inf")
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


def main():
    vocab = json.loads(find_input_file("vocab.json").read_text(encoding="utf-8"))
    with np.load(find_input_file("portable_model.npz")) as weights:
        test = pd.read_csv(find_input_file("test.csv"), dtype={"id": str})
        x = build_tfidf(
            test.text.fillna("").tolist(), vocab["char_vocab"], vocab["word_vocab"],
            weights["char_idf"], weights["word_idf"],
        )
        with threadpool_limits(limits=4):
            hidden = predict_scores(x, weights["input.weight"], weights["input.bias"], vocab["alpha"])
            scores = np.maximum(hidden, 0) @ weights["output.weight"].T + weights["output.bias"]
        preds = weights["classes"][scores.argmax(1)]
    assert test.id.is_unique and len(preds) == len(test)
    output = Path("/kaggle/working/submission.parquet")
    pd.DataFrame({"id": test.id, "model": preds}).to_parquet(output, index=False)
    print(f"Wrote {len(test)} predictions to {output}")


if __name__ == "__main__":
    main()
