"""Frozen Linear120k baseline from kaggle_submission/pool120k_kernel/infer.py."""

import numpy as np
from scipy import sparse
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.preprocessing import normalize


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

    return sparse.hstack(
        [_transform(char_cv, char_idf), _transform(word_cv, word_idf)], format="csr"
    )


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
            distances = norm[:, None] + (centers**2).sum(1) - 2 * (x @ centers.T)
            labels = distances.argmin(axis=1)
            if np.array_equal(labels, previous):
                break
            previous = labels
            membership = sparse.csr_matrix(
                (np.ones(len(rows), dtype=np.float32), (labels, rows)),
                shape=(30, len(rows)),
            )
            counts = np.bincount(labels, minlength=30)
            used = counts > 0
            centers[used] = (membership @ x).toarray()[used] / counts[used, None]
        distances = norm[:, None] + (centers**2).sum(1) - 2 * (x @ centers.T)
        labels = distances.argmin(axis=1)
        inertia = distances[rows, labels].sum()
        if inertia < best_inertia:
            best_inertia = inertia
            correction = (centers @ coef.T)[labels]
    return raw_scores - alpha * correction + intercept
