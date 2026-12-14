"""Evaluate per-answer Flash evidence. Run from the repository root with -m."""
from pathlib import Path
import argparse
import json

import numpy as np
import pandas as pd
from scipy.special import expit, softmax
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.preprocessing import StandardScaler

from .single_text import FLASH, PAIRS, pair_scores, rerank_36, rerank_flash, three_way
from .peer_style import adjust

ART = Path(__file__).resolve().parents[1] / "artifacts"
SRC = ART / "gemini_sibling"
OUT = SRC / "single"


def prepare():
    OUT.mkdir(exist_ok=True)
    p = pd.read_parquet(SRC / "data/gemini_pool.parquet")
    count = pd.crosstab(p.source_dataset, p.model)
    use = count[(count >= 40).sum(axis=1) >= 2].index
    pool = p.loc[p.source_dataset.isin(use), ["text", "model", "source_dataset"]]
    tr, va = splits()
    rows = pd.concat([tr, va])
    assert set(rows.text).isdisjoint(pool.text)
    pool.to_parquet(OUT / "pool.parquet", compression="zstd", index=False)
    rows[["text", "id"]].to_parquet(OUT / "eval.parquet", compression="zstd", index=False)


def splits():
    train, valid = [pd.read_parquet(ART / f"modernbert_large/official_{name}.parquet")
                    for name in ("train_2159", "val_540")]
    for col in ("prompt_id", "id", "text"):
        assert set(train[col]).isdisjoint(valid[col])
    return train, valid


def score(x, h):
    return x @ np.asarray(h["coef"]) + h["bias"]


def fit_head(x, y, groups):
    """Select C by log loss on train only. Fold assignment never becomes a feature."""
    folds = list(GroupKFold(5).split(x, y, groups))
    def fit_at(a, b, c):
        sc = StandardScaler().fit(a)
        clf = LogisticRegression(C=c, max_iter=500).fit(sc.transform(a), b)
        coef = clf.coef_[0] / sc.scale_
        return {"coef": coef.tolist(), "bias": float(clf.intercept_[0] - sc.mean_ @ coef)}
    trials = []
    for c in (.001, .01, .1, 1.):
        oof = np.zeros(len(y))
        for i, j in folds:
            oof[j] = score(x[j], fit_at(x[i], y[i], c))
        trials.append((log_loss(y, expit(oof)), c))
    ll, c = min(trials)
    return dict(fit_at(x, y, c), train_cv_nll=float(ll), C=c)


def data(ids):
    with np.load(OUT / "margins.npz") as d:
        frame = pd.DataFrame(np.hstack([d["words"], d["chars"]]), index=d["ids"])
        assert frame.index.is_unique
        text = frame.loc[ids].to_numpy()
    folder = ART / "qwen8b_depth/fusion/inputs"
    refs = [pd.read_csv(folder / f"{m}_features.csv", index_col="id") for m in ("flash", "glm53")]
    refs.append(pd.read_parquet(folder / "paired_token_features.parquet"))
    ref = np.column_stack([r.loc[ids].to_numpy() for r in refs])
    return text, ref


def classlm(ids):
    # Local trusted archive stores IDs as object arrays. Only 450 Flash rows were scored.
    with np.load(SRC / "out/epoch_2/scores_official.npz", allow_pickle=True) as d:
        assert d["classes"].tolist() == FLASH
        frames = [pd.DataFrame(d[k + "_feats"], index=d[k + "_ids"]) for k in ("train", "val")]
        frame = pd.concat(frames)
        assert frame.index.is_unique and set(ids) == set(frame.index)
        return frame.loc[ids].to_numpy()


def metric(y, lp):
    return dict(correct=int(((lp > 0) == y).sum()), n=len(y),
                auc=float(roc_auc_score(y, lp)), nll=float(log_loss(y, expit(lp))))


def raw_base(ids):
    # Fixed single-row logits only. Never read SimKNN, Sinkhorn, DP or test statistics.
    components = [
        ("qwen8b_depth/s2_00135.npz", 1.15),
        ("modernbert_large/runs/20261212_mbert_large_200k/stage2/evals/epoch_6/val_logits.npz", 3.67)]
    arrays = []
    for path, temp in components:
        with np.load(ART / path) as z:
            f = pd.DataFrame(z["logits"], index=z["ids"], columns=z["classes"])
            assert f.index.is_unique
            arrays.append(f.loc[ids].sort_index(axis=1).astype(float) / temp)
    base = (arrays[0] + arrays[1]) / 2
    return list(base.columns), softmax(base.to_numpy(), axis=1)


def evaluate():
    train, valid = splits()
    tr = train[train.model.isin(FLASH)]
    v = valid[valid.model.isin(FLASH)]
    rows = pd.concat([tr, v], ignore_index=True)
    text, ref = data(rows.id)
    clm = classlm(rows.id)
    methods = {"text": text, "ref": ref, "text_ref": np.c_[text, ref],
               "classlm": clm, "all": np.c_[text, ref, clm]}
    heads, results = {}, {}
    for name, x in methods.items():
        heads[name], results[name] = {}, {}
        for pair in PAIRS:
            key = pair[1] + "_vs_" + pair[0]
            mask = rows.model.isin(pair).to_numpy()
            target = (rows.model == pair[1]).to_numpy()
            a = mask & (rows.index < len(tr))
            b = mask & ~a
            h = fit_head(x[a], target[a], rows.prompt_id.to_numpy()[a])
            heads[name][key] = h
            results[name][key] = metric(target[b], score(x[b], h))
        # Each pair votes in log odds; force a coherent distribution over the three classes.
        pred = three_way(pair_scores(x[len(tr):], heads[name]))
        y = pd.Index(FLASH).get_indexer(v.model)
        results[name]["three_way"] = dict(correct=int((pred.argmax(1) == y).sum()),
                                         n=len(y), nll=float(log_loss(y, pred)))
    (OUT / "calibration.json").write_text(json.dumps(heads["text"], indent=2))
    (OUT / "heads.json").write_text(json.dumps(heads, indent=2))
    # No ground-truth routing. Only experts with scores for all 540 are eligible.
    classes, p = raw_base(valid.id)
    y = pd.Index(classes).get_indexer(valid.model)
    pair = valid.model.isin(FLASH[1:]).to_numpy()
    cols = [classes.index(m) for m in FLASH[1:]]
    t, r = data(valid.id)
    gate = np.isin(np.argpartition(p, -2, axis=1)[:, -2:], cols).all(axis=1)
    reports = {}
    for name, x in (("baseline", None), ("text", t), ("ref", r), ("text_ref", np.c_[t, r])):
        if x is None:
            q = p
        else:
            h = heads[name][FLASH[2] + "_vs_" + FLASH[1]]
            q = adjust(p, classes, -score(x, h), weight=.5)
        before, after = p.argmax(1), q.argmax(1)
        changed = before != after
        reports[name] = dict(correct=int((after == y).sum()), nll=float(log_loss(y, q)),
                             wins=int((changed & (y == after)).sum()),
                             losses=int((changed & (y == before)).sum()),
                             changes_outside_pair=int((changed & ~pair).sum()),
                             pair=metric(y[pair] == cols[1], np.log(q[pair, cols[1]] / q[pair, cols[0]])))
    # Exploratory second gate, motivated by the observed weakness on 3.7 vs 3.8.
    family = valid.model.isin(FLASH).to_numpy()
    for name, x in (("text", t), ("text_ref", np.c_[t, r])):
        q = rerank_36(p, classes, pair_scores(x, heads[name]))
        before, after = p.argmax(1), q.argmax(1)
        changed = before != after
        reports[name + "_36"] = dict(correct=int((after == y).sum()), nll=float(log_loss(y, q)),
                                      wins=int((changed & (y == after)).sum()),
                                      losses=int((changed & (y == before)).sum()),
                                      changes_outside_flash=int((changed & ~family).sum()),
                                      gated=int(np.any(p != q, axis=1).sum()))
    # Conditional 90-row comparison. ClassLM is unavailable outside this subset.
    cols3 = [classes.index(m) for m in FLASH]
    conditional = p[family][:, cols3]
    conditional /= conditional.sum(1, keepdims=True)
    targets = pd.Index(FLASH).get_indexer(v.model)
    selected = {}
    scores = []
    for key in heads["text"]:
        choice = min(heads, key=lambda k: heads[k][key]["train_cv_nll"])
        selected[key] = choice
        scores.append(score(methods[choice][len(tr):], heads[choice][key]))
    conditional_reports = {}
    for name, q in (("raw", conditional), ("text", three_way(pair_scores(t[family], heads["text"]))),
                    ("selected", three_way(np.column_stack(scores)))):
        if name != "raw":
            q = softmax(np.log(conditional) + .5 * np.log(q), axis=1)
        conditional_reports[name] = dict(correct=int((q.argmax(1) == targets).sum()),
                                         nll=float(log_loss(targets, q)))
    for name, x in (("text", t), ("text_ref", np.c_[t, r])):
        q = rerank_flash(p, classes, three_way(pair_scores(x, heads[name])))
        before, after = p.argmax(1), q.argmax(1)
        changed = before != after
        reports[name + "_flash"] = dict(correct=int((after == y).sum()), nll=float(log_loss(y, q)),
                                         wins=int((changed & (y == after)).sum()),
                                         losses=int((changed & (y == before)).sum()),
                                         changes_outside_flash=int((changed & ~family).sum()),
                                         gated=int(np.any(p != q, axis=1).sum()),
                                         pair=metric(y[pair] == cols[1], np.log(q[pair, cols[1]] / q[pair, cols[0]])))
    summary = dict(specialists=results, gate_rows=int(gate.sum()), full540=reports,
                   conditional90=conditional_reports, selected=selected)
    (OUT / "results.json").write_text(json.dumps(summary, indent=2))
    for name, m in results.items():
        print(name, list(m.values())[2], m["three_way"])
    print(reports)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--prepare", action="store_true")
    if parser.parse_args().prepare:
        prepare()
    else:
        evaluate()
