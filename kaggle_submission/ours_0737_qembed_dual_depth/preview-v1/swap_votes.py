"""Replacement votes shared by the live preview and the full 0737 ensemble."""
import json
from pathlib import Path
import re

import numpy as np
from scipy import sparse
from sklearn.feature_extraction.text import CountVectorizer, ENGLISH_STOP_WORDS, TfidfVectorizer
from sklearn.preprocessing import normalize

from ours_runners import center_self_included, log_softmax_np
from prompt_groups import capped_agglo


def qembed_groups(emb, threshold, log):
    emb32 = np.asarray(emb, dtype=np.float32)
    assert emb32.ndim == 2 and len(emb32) > 0 and np.isfinite(emb32).all()
    assert np.allclose(np.linalg.norm(emb32, axis=1), 1.0, atol=2e-3)
    groups = capped_agglo(emb32 @ emb32.T, 18, float(threshold))
    counts = np.bincount(groups)
    assert counts.max() <= 18
    log(
        "QEMBED_GROUPS_OK",
        len(emb32),
        "threshold",
        round(float(threshold), 5),
        "grouped",
        int((counts[groups] > 1).sum()),
        "largest",
        int(counts.max()),
    )
    return groups


def read_qembed(path, test_ids, labels, ntrain, group_sim, log):
    with np.load(path, allow_pickle=False) as z:
        assert z["ids"].tolist() == list(test_ids)
        names = z["labels"].astype(str).tolist()
        assert sorted(names) == sorted(labels) and len(names) == 18
        order = [names.index(c) for c in labels]
        plain = z["plain"][:, order].astype(np.float64)
        centered = z["centered"][:, order].astype(np.float64)
        bias = z["centered_bias"][order].astype(np.float64)
        finite = z["finite"].astype(bool)
        assert plain.shape == (len(test_ids), 18) and centered.shape == (len(test_ids), 18)
        assert bias.shape == (18,) and finite.shape == (len(test_ids),)
        assert np.isfinite(plain).all() and np.isfinite(centered).all() and np.isfinite(bias).all()
        assert z["query"].shape == (len(test_ids), 4096) and z["reference"].shape == (ntrain, 4096)
        gte = qembed_groups(z["query"], group_sim, log)
        gtr = qembed_groups(z["reference"], group_sim, log)
        return gte, gtr, plain, centered, bias, finite


def mix_qembed(
    P,
    plain,
    centered,
    bias,
    finite,
    Gte,
    weight,
    log,
    plain_scale=1.06,
    centered_scale=1.22,
    centered_weight=0.50,
):
    """Calibrated 8-depth Qwen3-Embedding-8B vote in the 40% post-GSQ Native slot."""
    assert 0 < weight < 1 and P.shape == plain.shape == centered.shape and np.isfinite(P).all()
    _, inv = np.unique(Gte, return_inverse=True)
    cnt = np.bincount(inv)
    means = np.zeros((len(cnt), 18), dtype=np.float64)
    np.add.at(means, inv, centered)
    means /= cnt[:, None]
    rel = centered - means[inv] + bias
    elig = (cnt[inv] >= 2) & (cnt[inv] <= 18)
    frac = np.where(elig, centered_weight, 0.0)[:, None]
    lp = log_softmax_np(
        (1.0 - frac) * log_softmax_np(plain * plain_scale)
        + frac * log_softmax_np(rel * centered_scale)
    )
    agreement = float((P.argmax(1) == lp.argmax(1)).mean())
    if len(P) >= 100 and agreement < 0.35:
        raise ValueError(f"Unexpected QEmbed label agreement {agreement:.4f}")
    share = (weight * finite.astype(np.float64))[:, None]
    Z = (1.0 - share) * np.log(np.maximum(P, 1e-15)) + share * lp
    probs = np.exp(log_softmax_np(Z))
    assert np.isfinite(probs).all() and np.allclose(probs.sum(1), 1.0)
    log(
        "QEMBED_VOTE_OK",
        weight,
        "agreement",
        round(agreement, 4),
        "grouped",
        int(elig.sum()),
        "nonfinite",
        int((~finite).sum()),
    )
    return probs


def run_debmark(spec, texts, labels, graph, log=print):
    from debmark import predict_deberta_logits

    path = Path(spec["ckpt"])
    assert (path / "marks.pt").is_file()
    raw = predict_deberta_logits(texts, path, labels)
    log("DEBMARK_OK", raw.shape)
    return spec["w"] * log_softmax_np(center_self_included(raw / spec["temp"], graph))


# --- Portable Linear V2 200k (4-view case-sensitive TF-IDF + SimKNN with bias kept) ---
_LV2_TOK = re.compile(r"\w+(?:['’]\w+)*|[^\w\s]|\n", re.UNICODE)
_LV2_FUNC = ENGLISH_STOP_WORDS.union(
    "would could should may might must need ought shall can did does had has having doing don isn aren't I'm it's that's yet though despite however hence thus whereas while without than also".lower().split()
)


class _LV2Frozen:
    def __init__(self, config, idf):
        config = dict(config)
        config["ngram_range"] = tuple(config["ngram_range"])
        self.vocabulary_ = {word: i for i, word in enumerate(config.pop("tokens"))}
        assert len(self.vocabulary_) == len(idf)
        self.cv = CountVectorizer(**config, vocabulary=self.vocabulary_, dtype=np.float32)
        self.idf = idf

    def transform(self, texts):
        x = self.cv.transform(texts)
        x.sort_indices()
        np.log(x.data, out=x.data)
        x.data += 1
        x.data *= self.idf[x.indices]
        return normalize(x, copy=False)


def _lv2_views(text):
    shapes = []
    grammatical = []
    for t in _LV2_TOK.findall(text):
        if t == "\n":
            token = "<NL>"
        elif not t[0].isalnum():
            token = t
        elif t.isnumeric():
            token = "<NUM>"
        else:
            kind = "U" if t.isupper() else "T" if t.istitle() else "l" if t.islower() else "m"
            shapes.append(kind + str(min(6, (len(t) + 1) // 2)))
            grammatical.append(t.lower() if t.lower() in _LV2_FUNC else "*")
            continue
        shapes.append(token)
        grammatical.append(token)
    return " ".join(shapes), " ".join(grammatical)


def _lv2_channels(texts):
    sh, fn = zip(*(_lv2_views(t) for t in texts))
    return texts, texts, sh, fn


def _lv2_encode(vs, texts):
    return sparse.hstack(
        [v.transform(x) * w for v, x, w in zip(vs, _lv2_channels(texts), [1.0, 0.82, 0.48, 0.58])],
        format="csr",
    )


def _lv2_neighbors(texts):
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
    rows, cols, vals = [], [], []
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


def predict_linear_v2(texts, folder):
    texts = [str(t) for t in texts]
    folder = Path(folder)
    with np.load(folder / "views.npz", allow_pickle=False) as a:
        meta = json.loads(a["config"].tobytes().decode())
        assert len(meta) == 4
        vs = [_LV2Frozen(c, a[f"idf{i}"]) for i, c in enumerate(meta)]
    with np.load(folder / "linear_v2.npz", allow_pickle=False) as f:
        w, b, classes = f["w"], f["bias"], f["labels"].astype(str).tolist()
    assert w.shape == (sum(len(v.vocabulary_) for v in vs), 18) and len(set(classes)) == 18
    z = np.vstack([_lv2_encode(vs, texts[i : i + 512]) @ w for i in range(0, len(texts), 512)])
    z = z.astype(np.float64)
    z -= (_lv2_neighbors(texts) @ z)
    z += b.astype(np.float64)
    assert z.shape == (len(texts), 18) and np.isfinite(z).all()
    return z, classes


def run_linear_v2(spec, texts, labels, graph, log=print):
    z, classes = predict_linear_v2(texts, spec["ckpt"])
    assert sorted(classes) == sorted(labels)
    z = z[:, [classes.index(c) for c in labels]]
    scale = float(spec.get("scale", 2.434))
    log("LINEAR_V2_OK", z.shape)
    return spec["w"] * log_softmax_np(z * scale)
