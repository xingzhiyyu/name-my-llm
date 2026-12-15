"""Case-sensitive word, character, word-shape and grammatical style views."""

import re
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer, ENGLISH_STOP_WORDS
from scipy import sparse
from sklearn.preprocessing import normalize

TOK = re.compile(r"\w+(?:['’]\w+)*|[^\w\s]|\n", re.UNICODE)
FUNC = ENGLISH_STOP_WORDS.union(
    "would could should may might must need ought shall can did does had has having doing don isn aren't I'm it's that's yet though despite however hence thus whereas while without than also".lower().split()
)


def views(text):
    shapes = []
    grammatical = []
    for t in TOK.findall(text):
        if t == "\n":
            token = "<NL>"
        elif not t[0].isalnum():
            token = t
        elif t.isnumeric():
            token = "<NUM>"
        else:
            kind = (
                "U"
                if t.isupper()
                else "T" if t.istitle() else "l" if t.islower() else "m"
            )
            shapes.append(kind + str(min(6, (len(t) + 1) // 2)))
            grammatical.append(t.lower() if t.lower() in FUNC else "*")
            continue
        shapes.append(token)
        grammatical.append(token)
    return " ".join(shapes), " ".join(grammatical)


def channels(texts):
    sh, fn = zip(*(views(t) for t in texts))
    return texts, texts, sh, fn


def fit(texts):
    vs = []
    for x, m, opt in zip(
        channels(texts),
        [100000, 50000, 20000, 20000],
        [
            dict(analyzer="char", ngram_range=(2, 5)),
            dict(token_pattern=r"(?u)\w+|[^\w\s]", ngram_range=(1, 2)),
            dict(token_pattern=r"\S+", ngram_range=(2, 4)),
            dict(token_pattern=r"\S+", ngram_range=(1, 4)),
        ],
    ):
        v = TfidfVectorizer(
            sublinear_tf=True,
            lowercase=False,
            dtype=np.float32,
            min_df=2,
            max_features=m,
            **opt
        ).fit(x)
        vs.append(v)
    return vs


def encode(vs, texts):
    return sparse.hstack(
        [
            v.transform(x) * w
            for v, x, w in zip(vs, channels(texts), [1.0, 0.82, 0.48, 0.58])
        ],
        format="csr",
    )


def neighbors(texts):
    """Self-included SimKNN. Fit separately on each text collection."""
    n = len(texts)
    if n < 20:
        return sparse.csr_matrix((n, n), dtype=np.float32)
    parts = []
    for a, r in [("word", (1, 2)), ("char_wb", (3, 5))]:
        try:
            parts.append(
                TfidfVectorizer(
                    analyzer=a,
                    ngram_range=r,
                    min_df=2,
                    max_features=80000,
                    sublinear_tf=True,
                    dtype=np.float32,
                ).fit_transform(texts)
            )
        except ValueError:
            pass
    if not parts:
        return sparse.csr_matrix((n, n), dtype=np.float32)
    X = normalize(sparse.hstack(parts, format="csr"))
    rows = []
    cols = []
    vals = []
    for lo in range(0, n, 256):
        sim = (X[lo : lo + 256] @ X.T).toarray()
        for i, row in enumerate(sim, lo):
            row[i] = 0
            ix = np.flatnonzero(row >= 0.175)
            if not len(ix):
                continue
            if len(ix) > 20:
                ix = ix[np.argpartition(row[ix], -20)[-20:]]
            w = row[ix]
            mass = w.sum()
            neff = mass**2 / (w @ w)
            ix = np.append(ix, i)
            w = np.append(w, mass / neff)
            rows.extend([i] * len(ix))
            cols.extend(ix)
            vals.extend(w / w.sum() * neff / (neff + 2))
    return sparse.csr_matrix((vals, (rows, cols)), shape=(n, n), dtype=np.float32)
