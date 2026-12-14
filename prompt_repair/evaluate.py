"""Run from project root with python -m prompt_repair.evaluate. No submission or training jobs."""
from itertools import combinations
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from gemini_sibling.peer_style import PAIR, adjust, features, fit
from kaggle_submission.kernel.infer import build_tfidf
from kaggle_submission.six_model_pb115_prompt_dp_ab_kernel.prompt_dp_stage import (
    apply_prompt_dp_logprobs, extract_prompt_clusters_sparse,
)
from .repair import repair

ROOT = Path(__file__).resolve().parents[1]
ART = ROOT / "artifacts"
OUT = ART / "prompt_repair"


def portable(texts):
    folder = ROOT / "kaggle_submission/pool120k_dataset"
    vocab = json.loads((folder / "vocab.json").read_text())
    with np.load(folder / "portable_model.npz") as w:
        return build_tfidf(texts, vocab["char_vocab"], vocab["word_vocab"],
                           w["char_idf"], w["word_idf"]).astype(np.float32)


def audit(groups, prompts):
    # Prompt labels are only used after inference for measuring false joins.
    pairs = {pair for g in groups for pair in combinations(sorted(g), 2)}
    return {"covered": sum(map(len, groups)), "groups": len(groups),
            "pairs": len(pairs), "wrong_pairs": sum(int(prompts[i] != prompts[j]) for i, j in pairs)}


def changed_only(left, right):
    same = {tuple(sorted(g)) for g in left} & {tuple(sorted(g)) for g in right}
    return [[g for g in side if tuple(sorted(g)) not in same] for side in (left, right)]


def compare(probs, y, before, after, ids, strict, full):
    lp = np.log(np.maximum(probs, 1e-12))
    if not full:
        # Identical clusters have exactly zero contribution to the paired difference.
        before, after = changed_only(before, after)
    a, b = [apply_prompt_dp_logprobs(lp, groups)[0] for groups in (before, after)]
    p, q = a.argmax(1), b.argmax(1)
    good, new = p == y, q == y
    delta = new.astype(int) - good.astype(int)
    result = dict(wins=int((delta > 0).sum()), losses=int((delta < 0).sum()),
                  net=int(delta.sum()), strict_net=int(delta[strict].sum()),
                  delta_nll=float((a-b)[np.arange(len(y)), y].mean()))
    if full:
        result.update(before=int(good.sum()), after=int(new.sum()),
                      strict_before=int(good[strict].sum()), strict_after=int(new[strict].sum()),
                      nll_before=float(-a[np.arange(len(y)), y].mean()),
                      nll_after=float(-b[np.arange(len(y)), y].mean()),
                      changed_ids=ids[p != q].tolist())
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--initial", action="store_true", help="Reproduce the unguarded prototype")
    initial = parser.parse_args().initial
    folder = OUT / "initial" if initial else OUT
    train = pd.read_parquet(ART / "modernbert_large/official_train_2159.parquet")
    valid = pd.read_parquet(ART / "modernbert_large/official_val_540.parquet")
    assert set(train.prompt_id).isdisjoint(valid.prompt_id)
    assert set(train.text).isdisjoint(valid.text)
    with np.load(ART / "qwen8b_depth/fusion/probs.npz") as f:
        d = {k: f[k] for k in ("ids", "classes", "y", "strict", "s8000_old", "hold_e2_replace")}
    assert valid.id.is_unique and len(set(d["ids"])) == len(valid)
    v = valid.set_index("id").loc[d["ids"]]
    assert np.array_equal(v.model, d["classes"][d["y"]])
    assert d["strict"].dtype == bool
    folder.mkdir(parents=True, exist_ok=True)
    model = fit(features(train.text), train.model)
    evidence = model.decision_function(features(v.text))
    is_pair = v.model.isin(PAIR)
    result = {"n": len(v), "strict_n": int(d["strict"].sum()), "peer_style": {
        "auc": float(roc_auc_score(v.model[is_pair] == PAIR[0], evidence[is_pair])),
        "pair_n": int(is_pair.sum())}}
    keys = ["s8000_old", "hold_e2_replace"]
    for k in keys:
        p = d[k]
        q = adjust(p, d["classes"], evidence)
        result["peer_style"][k] = [int((a.argmax(1) == d["y"]).sum()) for a in (p, q)]
    x = portable(v.text)
    stress = []
    runs = range(5) if initial else [*range(5), *range(100, 105), *range(200, 205)]
    for keep, seeds in [(1., [0]), (.75, runs), (.50, runs), (.30, runs)]:
        for seed in seeds:
            idx = np.sort(np.random.default_rng(seed).choice(len(v), round(keep*len(v)), replace=False))
            sub = v.iloc[idx]
            a = extract_prompt_clusters_sparse(x[idx])
            b = repair(sub.text.tolist(), a, guarded=not initial)
            stats = {k: compare(d[k][idx], d["y"][idx], a, b, d["ids"][idx],
                                d["strict"][idx], keep == 1) for k in keys}
            audits = [audit(groups, sub.prompt_id.to_numpy()) for groups in (a, b)]
            if keep == 1:
                result.update(audits=audits, full=stats)
                for k in keys:
                    changed = v.loc[stats[k]["changed_ids"]]
                    stats[k]["affected_prompts"] = int(changed.prompt_id.nunique())
                print(json.dumps(result, indent=2), flush=True)
            else:
                for k in keys:
                    stress.append(dict(keep=keep, seed=seed, model=k, rows=len(idx),
                                       added_pairs=audits[1]["pairs"] - audits[0]["pairs"],
                                       false_added=audits[1]["wrong_pairs"] - audits[0]["wrong_pairs"],
                                       **stats[k]))
    table = pd.DataFrame(stress)
    table.to_csv(folder / "stress.csv", index=False)
    print(table.groupby(["keep", "model"])[["added_pairs", "false_added", "wins", "losses", "net", "delta_nll"]].mean())
    # Larger corpus: evaluate real seed groups separately from the 540-row split.
    seeds = extract_prompt_clusters_sparse(portable(train.text))
    extended = repair(train.text.tolist(), seeds, guarded=not initial)
    result["train_audits"] = [audit(g, train.prompt_id.to_numpy()) for g in (seeds, extended)]
    print(result["train_audits"])
    (folder / "results.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
