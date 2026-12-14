"""Independent Flash pair classifiers. Input at prediction time is one answer."""
from pathlib import Path
from itertools import combinations
import gzip
import json

import numpy as np
import pandas as pd
from scipy.special import softmax
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC

FLASH = [f"gemini-3.{v}-flash" for v in (6, 7, 8)]
PAIRS = list(combinations(FLASH, 2))
VIEWS = dict(words=dict(analyzer="word", ngram_range=(1, 2)),
             chars=dict(analyzer="char", ngram_range=(3, 5)))


def source_weights(pool, pair):
    """Within a source both sides get equal weight, limited by the rarer side."""
    counts = pd.crosstab(pool.source_dataset, pool.model)[list(pair)]
    support = counts.min(axis=1)
    support = support[support >= 40]
    w = np.zeros(len(pool))
    for source, mass in support.items():
        for cls in pair:
            w[(pool.source_dataset == source) & (pool.model == cls)] = mass / counts.loc[source, cls]
    if not w.any():
        raise ValueError(f"No balanced sources for {pair}")
    return w


def train(pool, evaluation, folder):
    assert not set(pool.text).intersection(evaluation.text)
    assert evaluation.id.is_unique
    weights = [source_weights(pool, pair) for pair in PAIRS]
    results = dict(ids=evaluation.id.to_numpy(dtype=str))
    for view, args in VIEWS.items():
        vec = TfidfVectorizer(**args, dtype=np.float32, min_df=8, max_features=85000,
                              sublinear_tf=True, lowercase=False)
        x = vec.fit_transform(pool.text)
        z = vec.transform(evaluation.text)
        models = []
        for pair, w in zip(PAIRS, weights):
            keep = w > 0
            y = (pool.model.to_numpy()[keep] == pair[1]).astype(int)
            svm = LinearSVC(C=1., dual=True, max_iter=2000, random_state=47)
            svm.fit(x[keep], y, sample_weight=w[keep])
            models.append(svm)
            print(view, pair, int(keep.sum()), w.sum(), flush=True)
        coef = np.vstack([m.coef_[0] for m in models]).astype(np.float32)
        bias = np.array([m.intercept_[0] for m in models])
        results[view] = z @ coef.T + bias
        with gzip.open(folder / (view + ".json.gz"), "wt", encoding="utf8") as f:
            json.dump(vec.get_feature_names_out().tolist(), f)
        np.savez_compressed(folder / (view + ".npz"), coef=coef, bias=bias, idf=vec.idf_)
        del x, z
    np.savez_compressed(folder / "margins.npz", **results)


def pair_scores(x, head):
    return np.column_stack([x @ np.asarray(head[b + "_vs_" + a]["coef"])
                            + head[b + "_vs_" + a]["bias"] for a, b in PAIRS])


def three_way(scores):
    """Least-squares projection of three pairwise log odds onto three class logits."""
    z = np.zeros_like(scores, dtype=float)
    for col, (a, b) in enumerate(PAIRS):
        z[:, FLASH.index(a)] -= scores[:, col] / 3
        z[:, FLASH.index(b)] += scores[:, col] / 3
    return softmax(z, axis=1)


def rerank_36(p, classes, scores, weight=.5):
    """Only change odds of the original top two when comparing 3.6 vs 3.7 or 3.8."""
    q = np.array(p, dtype=float, copy=True)
    if (q.ndim != 2 or q.shape[1] != len(classes) or scores.shape != (len(q), 3)
            or not np.isfinite(q).all() or not np.isfinite(scores).all()
            or (q < 0).any() or not np.allclose(q.sum(1), 1)):
        raise ValueError("Invalid probabilities or margins")
    top = np.argpartition(q, -2, axis=1)[:, -2:]
    for k, (a, b) in enumerate(PAIRS[:2]):
        i, j = list(classes).index(a), list(classes).index(b)
        rows = np.isin(top, [i, j]).all(axis=1)
        left, right = q[rows, i], q[rows, j]
        shifted = right * np.exp(weight * np.clip(scores[rows, k], -2, 2))
        q[rows, i] = (left + right) * left / (left + shifted)
        q[rows, j] = left + right - q[rows, i]
    return q


def rerank_flash(probs, classes, sibling, weight=.5):
    """Reweight within the Flash family when the base model's top two both belong to it."""
    p = np.array(probs, dtype=float, copy=True)
    if p.ndim != 2 or p.shape[1] != len(classes) or sibling.shape != (len(p), 3):
        raise ValueError("Batch dimensions disagree")
    for values in (p, sibling):
        if not np.isfinite(values).all() or (values < 0).any() or not np.allclose(values.sum(1), 1):
            raise ValueError("Expected normalized probabilities")
    cols = [list(classes).index(c) for c in FLASH]
    gated = np.isin(np.argpartition(p, -2, axis=1)[:, -2:], cols).all(1)
    cell = np.ix_(gated, cols)
    prev = p[cell]
    updated = prev * np.maximum(sibling[gated], 1e-12) ** weight
    p[cell] = updated * (prev.sum(1, keepdims=True) / updated.sum(1, keepdims=True))
    return p


class Detector:
    """Load portable linear models and logistic calibration, with no batch normalization."""
    def __init__(self, folder):
        folder = Path(folder)
        self.views = []
        for view, args in VIEWS.items():
            with gzip.open(folder / (view + ".json.gz"), "rt", encoding="utf8") as f:
                vocab = json.load(f)
            vec = TfidfVectorizer(**args, vocabulary=vocab, sublinear_tf=True,
                                  lowercase=False, dtype=np.float32)
            with np.load(folder / (view + ".npz")) as data:
                vec.idf_ = data["idf"]
                self.views.append((vec, data["coef"], data["bias"]))
        self.head = json.loads((folder / "calibration.json").read_text())

    def margins(self, texts):
        return np.hstack([vec.transform(texts) @ coef.T + bias for vec, coef, bias in self.views])

    def predict(self, text):
        if not isinstance(text, str) or not text.strip():
            raise ValueError("An answer is required")
        probs = three_way(pair_scores(self.margins([text]), self.head))[0]
        return dict(zip(FLASH, probs.tolist()))

    def rerank(self, texts, probs, classes):
        return rerank_flash(probs, classes, three_way(pair_scores(self.margins(texts), self.head)))


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--dir", type=Path, default=Path("."))
    p.add_argument("--text", help="Classify one answer instead of fitting the source models")
    args = p.parse_args()
    if args.text is not None:
        print(Detector(args.dir).predict(args.text))
    else:
        train(pd.read_parquet(args.dir / "pool.parquet"),
              pd.read_parquet(args.dir / "eval.parquet"), args.dir)
