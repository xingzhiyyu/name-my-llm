"""Kaggle inference script for Name That LLM (TF-IDF + K-Means centering alpha=1.0, scheme=18)."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.cluster import KMeans
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.preprocessing import normalize


def find_input_file(filename: str) -> Path:
    root = Path("/kaggle/input")
    direct_candidates = [
        root / "name-that-llm" / filename,
        root / "competitions" / "name-that-llm" / filename,
        root / "name-that-llm-tfidf-centered" / filename,
        root / "datasets" / "xingzhiyu111" / "name-that-llm-tfidf-centered" / filename,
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
        dtype=np.float64,
    )
    word_cv = CountVectorizer(
        analyzer="word",
        ngram_range=(1, 2),
        lowercase=True,
        token_pattern=r"(?u)\b\w\w+\b",
        vocabulary=word_vocab,
        dtype=np.float64,
    )

    def _transform(cv, idf):
        mat = cv.transform(texts).astype(np.float64)
        if mat.nnz > 0:
            mat.data = 1.0 + np.log(mat.data)
        mat = mat @ sparse.diags(idf, format="csr")
        return normalize(mat, norm="l2", copy=False)

    return sparse.hstack([_transform(char_cv, char_idf), _transform(word_cv, word_idf)], format="csr")


def main():
    vocab_payload = json.loads(find_input_file("vocab.json").read_text(encoding="utf-8"))
    weights = np.load(find_input_file("portable_model.npz"), allow_pickle=True)

    test_path = find_input_file("test.csv")
    test_df = pd.read_csv(test_path)
    texts = test_df["text"].fillna("").astype(str).tolist()

    x = build_tfidf(
        texts,
        vocab_payload["char_vocab"],
        vocab_payload["word_vocab"],
        weights["char_idf"],
        weights["word_idf"],
    )
    coef = weights["coef"]
    intercept = weights["intercept"]
    classes = weights["classes"]
    alpha = float(vocab_payload["config"]["alpha"])
    scheme = str(vocab_payload["config"]["scheme"])

    n = x.shape[0]
    raw_scores = x @ coef.T
    if n >= 2:
        k = 30 if scheme == "fixed30" else max(2, round(n / int(scheme)))
        km = KMeans(n_clusters=min(k, n), n_init=3, max_iter=100, random_state=42).fit(x)
        centroid_scores = km.cluster_centers_ @ coef.T
        scores = raw_scores - alpha * centroid_scores[km.labels_] + intercept
    else:
        scores = raw_scores + intercept

    preds = classes[np.argmax(scores, axis=1)]
    sub = pd.DataFrame({
        "id": test_df["id"].astype(str),
        "model": pd.Series(preds, dtype="object"),
    })
    out_path = Path("submission.parquet")
    sub.to_parquet(out_path, index=False)
    print(f"Wrote {out_path} with shape={sub.shape}")
    print(sub.head(5))


if __name__ == "__main__":
    main()
