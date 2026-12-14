"""Text-only peer comparisons for Gemini Flash. No IDs or base predictions in training."""
import re
from collections import Counter

import numpy as np
from scipy.special import expit
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

PAIR = ("gemini-3.7-flash", "gemini-3.8-flash")
WORD = re.compile(r"[a-z]+(?:['’][a-z]+)?", re.I)
END = re.compile(r"[.!?]+(?:\s+|$)")


def _measure(text, words, peers):
    n = max(len(words), 1)
    lengths = [len(WORD.findall(s)) for s in END.split(text) if s.strip()]
    lengths = lengths or [0]
    rhythm = [len(text) / n, len(lengths), np.std(lengths), lengths[0] / n,
              lengths[-1] / n, text.count(",") / n, text.count(":") / n,
              text.count(";") / n, len(set(words)) / n,
              sum(w.endswith("ing") for w in words) / n,
              sum(w.endswith("ly") for w in words) / n]
    # Measure reuse across nearby responses, independently of the identity of the words.
    echo = []
    for order in (1, 2):
        def grams(seq):
            return set(zip(*(seq[i:] for i in range(order))))
        counts = Counter(g for peer in peers for g in grams(peer))
        for section in (words, words[:20], words[-20:]):
            units = grams(section)
            hits = [counts[g] for g in units] or [0]
            echo.extend([np.mean(hits) / max(len(peers), 1), hits.count(0) / len(hits)])
    return [np.log(n), *rhythm, *echo]


def features(texts, k=12):
    """Compute features within an unlabeled batch. Shrink peer contrasts for isolated rows."""
    texts = list(texts)
    tokens = [WORD.findall(t.lower()) for t in texts]
    if not any(tokens):
        return np.zeros((len(texts), 48))
    x = TfidfVectorizer(token_pattern=r"(?u)\b\w+\b", sublinear_tf=True,
                        stop_words="english", dtype=np.float32)
    try:
        x = x.fit_transform(texts)
    except ValueError as e:
        if "empty vocabulary" not in str(e):
            raise
        x = TfidfVectorizer(analyzer="char").fit_transform(texts)
    neighbors = []
    for start in range(0, len(texts), 256):
        block = (x[start:start + 256] @ x.T).toarray()
        for i, row in enumerate(block, start):
            row[i] = 0
            top = np.argsort(-row)[:k]
            idx = top[row[top] >= .10]
            neighbors.append((idx, row[idx].astype(float) ** 2))
    raw = np.array([_measure(t, words, [tokens[j] for j in idx])
                    for t, words, (idx, _) in zip(texts, tokens, neighbors)])
    rel = np.array([w @ (v - raw[idx]) / (.12 + w.sum())
                    for v, (idx, w) in zip(raw, neighbors)])
    return np.column_stack([raw, rel])


def fit(x, labels):
    labels = np.asarray(labels)
    keep = np.isin(labels, PAIR)
    model = make_pipeline(StandardScaler(), LogisticRegression(C=.02, class_weight="balanced"))
    return model.fit(x[keep], labels[keep] == PAIR[0])


def adjust(probs, classes, evidence, weight=.5):
    """Shift conditional odds only. Preserve family mass and guard unrelated winners."""
    a, b = [list(classes).index(c) for c in PAIR]
    p = np.array(probs, dtype=float, copy=True)
    if not (np.isfinite(p).all() and (p >= 0).all() and np.allclose(p.sum(1), 1, atol=1e-5)):
        raise ValueError("Expected normalized probabilities")
    delta = weight * np.clip(np.asarray(evidence, dtype=float), -2, 2)
    if delta.shape != (len(p),) or not np.isfinite(delta).all():
        raise ValueError("Expected one finite score per row")
    top = np.argpartition(p, -2, axis=1)[:, -2:]
    rows = np.isin(top, [a, b]).all(1) & (p[:, a] > 0) & (p[:, b] > 0) & (delta != 0)
    mass = p[rows, a] + p[rows, b]
    odds = np.log(p[rows, a]) - np.log(p[rows, b])
    p[rows, a] = mass * expit(odds + delta[rows])
    p[rows, b] = mass - p[rows, a]
    return p
