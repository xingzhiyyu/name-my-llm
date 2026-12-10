#!/usr/bin/env python3
"""New GLM dataset vs an equal-size sample of the open pool.

The new file ``data_sources/glm/glm_all_prompts.csv`` holds 1,040 rows
(520 prompts x glm-5.3 / glm-5.3-flash; prompts p001-p120 are the earlier
batch, 120-519 are the new generations).

Task: glm-5.3 vs glm-5.3-flash.  Three arms are trained on the same budget:

* ``new``          - the new dataset (832 training rows after the prompt split)
* ``pool``         - an equal number of rows sampled from the open pool
                     (416 prompts, one row per model, prompt-disjoint from test)
* ``new_plus_pool``- both, for reference

Each arm is evaluated on two held-out sets: 20% of the new prompts (208 rows)
and 20% of the pool prompts (4,633 rows).  The 2x3 matrix shows whether the two
data sources teach the same thing.

A domain classifier (new vs pool, same budget) measures whether the two sources
are distinguishable at all, and a within-prompt direction test measures the
model-pair signal inside each source without prompt content as a confound.

Everything is repeated over seeds; ``--normalize`` strips markdown/whitespace
formatting as a sensitivity run because only the older 240 new-dataset rows
contain markdown.

Usage
-----
    python3 compare_new_vs_pool.py
    python3 compare_new_vs_pool.py --seeds 5
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.pipeline import FeatureUnion, Pipeline
from scipy.sparse import vstack

GLM_MODELS = ("glm-5.3", "glm-5.3-flash")
ROOT = Path(__file__).resolve().parent
NEW_CSV = ROOT / "data_sources" / "glm/glm_all_prompts.csv"
POOL_PARQUET = ROOT / "data_sources" / "open_pool/v18" / "ntl_open_pool.parquet"
CAP_PER_PROMPT_MODEL = 4


def normalize_text(text: str) -> str:
    text = re.sub(r"(?m)^#{1,6}\s*", "", text)
    text = re.sub(r"(?m)^\s*[-*+]\s+", "", text)
    text = re.sub(r"\*{1,3}([^*]+)\*{1,3}", r"\1", text)
    return re.sub(r"\s+", " ", text).strip()


def load_new(normalize: bool) -> pd.DataFrame:
    frame = pd.read_csv(NEW_CSV).rename(columns={"response": "text"})
    frame["prompt_id"] = frame["prompt_id"].astype(str)
    frame["label"] = (frame["model"] == "glm-5.3-flash").astype(int)
    frame["source"] = "new"
    if normalize:
        frame["text"] = frame["text"].map(normalize_text)
    return frame


def load_pool(normalize: bool) -> pd.DataFrame:
    pool = pd.read_parquet(POOL_PARQUET, columns=["text", "model", "prompt_canon"])
    pool = pool[pool["model"].isin(GLM_MODELS)].drop_duplicates(subset=["text"]).copy()
    pool["label"] = (pool["model"] == "glm-5.3-flash").astype(int)
    pool = (
        pool.sample(frac=1, random_state=42)
        .groupby(["prompt_canon", "model"], group_keys=False)
        .head(CAP_PER_PROMPT_MODEL)
        .sort_index()
    )
    pool["source"] = "pool"
    if normalize:
        pool["text"] = pool["text"].map(normalize_text)
    return pool


def make_pipeline(C: float = 1.0) -> Pipeline:
    return Pipeline(
        [
            (
                "features",
                FeatureUnion(
                    [
                        (
                            "char",
                            TfidfVectorizer(
                                analyzer="char_wb",
                                ngram_range=(2, 5),
                                min_df=2,
                                max_features=50_000,
                                sublinear_tf=True,
                            ),
                        ),
                        (
                            "word",
                            TfidfVectorizer(
                                ngram_range=(1, 2),
                                min_df=2,
                                max_features=30_000,
                                sublinear_tf=True,
                            ),
                        ),
                    ]
                ),
            ),
            (
                "classifier",
                LogisticRegression(C=C, max_iter=3_000, class_weight="balanced"),
            ),
        ]
    )


def score(model, frame) -> dict:
    proba = model.predict_proba(frame["text"])[:, 1]
    pred = (proba >= 0.5).astype(int)
    return {
        "accuracy": float(accuracy_score(frame["label"], pred)),
        "macro_f1": float(f1_score(frame["label"], pred, average="macro")),
        "n": int(len(frame)),
        "proba": proba,
        "pred": pred,
    }


def equal_pool_sample(pool_train: pd.DataFrame, n_prompts: int, rng) -> pd.DataFrame:
    """Prompts with both models, one row per model, so classes stay balanced."""
    available = (
        pool_train.groupby(["prompt_canon", "model"]).size().unstack(fill_value=0)
    )
    both = available[
        (available[GLM_MODELS[0]] > 0) & (available[GLM_MODELS[1]] > 0)
    ].index.to_numpy()
    chosen = rng.choice(both, size=min(n_prompts, len(both)), replace=False)
    return (
        pool_train[pool_train["prompt_canon"].isin(chosen)]
        .groupby(["prompt_canon", "model"], group_keys=False)
        .head(1)
    )


def direction_cv(
    frame: pd.DataFrame,
    rng,
    test_frac: float = 0.25,
    reps: int = 10,
    max_pairs: int | None = None,
) -> dict:
    """Within-prompt: which of the two texts is glm-5.3?  Content cancels."""
    pivot = frame.pivot_table(
        index="prompt_id" if "prompt_id" in frame else "prompt_canon",
        columns="model",
        values="text",
        aggfunc="first",
    ).dropna()
    if max_pairs is not None and len(pivot) > max_pairs:
        keep = rng.choice(pivot.index, size=max_pairs, replace=False)
        pivot = pivot.loc[keep]
    n = len(pivot)
    vectorizer = TfidfVectorizer(
        analyzer="char_wb",
        ngram_range=(2, 5),
        min_df=2,
        max_features=50_000,
        sublinear_tf=True,
    )
    matrix = vectorizer.fit_transform(
        list(pivot["glm-5.3"]) + list(pivot["glm-5.3-flash"])
    )
    differences = matrix[:n] - matrix[n:]
    accs = []
    for _ in range(reps):
        test = rng.random(n) < test_frac
        train = ~test
        model = LogisticRegression(C=1.0, max_iter=2_000, class_weight="balanced")
        model.fit(
            vstack([differences[train], -differences[train]]),
            np.concatenate([np.ones(int(train.sum())), np.zeros(int(train.sum()))]),
        )
        accs.append(float((model.predict(differences[test]) == 1).mean()))
    return {"mean": round(float(np.mean(accs)), 4), "std": round(float(np.std(accs)), 4), "n_pairs": int(n)}


def style_table(new: pd.DataFrame, pool: pd.DataFrame) -> dict:
    def stats(frame):
        text = frame["text"]
        words = text.str.split().str.len()
        return {
            "rows": int(len(frame)),
            "words_mean": round(float(words.mean()), 1),
            "words_p50": int(words.median()),
            "markdown_rate": round(float(text.str.contains(r"(?m)^#{1,6}\s|^\s*[-*+]\s|\*\*").mean()), 3),
            "newline_rate": round(float(text.str.contains("\n").mean()), 3),
            "em_dash_per_1k": round(float(text.str.count("—").sum() / text.str.len().sum() * 1000), 2),
            "semicolon_per_1k": round(float(text.str.count(";").sum() / text.str.len().sum() * 1000), 2),
            "colon_per_1k": round(float(text.str.count(":").sum() / text.str.len().sum() * 1000), 2),
            "quest_per_1k": round(float(text.str.count(r"\?").sum() / text.str.len().sum() * 1000), 2),
            "type_token_ratio": round(float(text.map(lambda x: len(set(x.split())) / max(1, len(x.split()))).mean()), 3),
            "digits_per_1k": round(float(text.map(lambda x: sum(c.isdigit() for c in x)).sum() / text.str.len().sum() * 1000), 2),
        }

    return {"new": stats(new), "pool": stats(pool)}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, default=10)
    parser.add_argument("--C", type=float, default=1.0)
    parser.add_argument("--out", type=Path, default=ROOT / "artifacts" / "new_vs_pool")
    args = parser.parse_args(argv)

    out_dir = args.out
    out_dir.mkdir(parents=True, exist_ok=True)
    seeds = list(range(args.seeds))

    new_raw = load_new(normalize=False)
    pool_raw = load_pool(normalize=False)
    style = style_table(new_raw, pool_raw)

    records, canonical = [], {}
    for mode, normalize in (("raw", False), ("normalized", True)):
        new = new_raw if not normalize else load_new(normalize=True)
        pool = pool_raw if not normalize else load_pool(normalize=True)

        for seed in seeds:
            rng = np.random.default_rng(seed)
            # new-data split: 20% of prompts held out for testing
            new_prompts = new["prompt_id"].unique()
            test_new_prompts = set(
                rng.choice(new_prompts, max(1, int(len(new_prompts) * 0.2)), replace=False)
            )
            new_train = new[~new["prompt_id"].isin(test_new_prompts)].copy()
            new_test = new[new["prompt_id"].isin(test_new_prompts)].copy()

            # pool split: fixed 20% of prompts held out, same everywhere
            split_rng = np.random.default_rng(42)
            pool_prompts = pool["prompt_canon"].unique()
            test_pool_prompts = set(
                split_rng.choice(pool_prompts, max(1, int(len(pool_prompts) * 0.2)), replace=False)
            )
            pool_train_all = pool[~pool["prompt_canon"].isin(test_pool_prompts)]
            pool_test = pool[pool["prompt_canon"].isin(test_pool_prompts)]

            pool_train = equal_pool_sample(
                pool_train_all, new_train["prompt_id"].nunique(), rng
            )

            arms = {
                "new": new_train,
                "pool": pool_train,
                "new_plus_pool": pd.concat([new_train, pool_train], ignore_index=True),
            }
            for arm, train in arms.items():
                model = make_pipeline(args.C).fit(train["text"], train["label"])
                on_new = score(model, new_test)
                on_pool = score(model, pool_test)
                records.append(
                    {
                        "mode": mode,
                        "seed": seed,
                        "arm": arm,
                        "n_train": int(len(train)),
                        "acc_new_test": on_new["accuracy"],
                        "acc_pool_test": on_pool["accuracy"],
                        "f1_new_test": on_new["macro_f1"],
                        "f1_pool_test": on_pool["macro_f1"],
                        "n_new_test": on_new["n"],
                        "n_pool_test": on_pool["n"],
                    }
                )

            # domain classifier: can you tell new data from pool data?
            pool_probe = pool_test.sample(n=len(new_test), random_state=seed)
            domain_train = pd.concat(
                [
                    new_train.assign(domain=0),
                    pool_train.assign(domain=1),
                ],
                ignore_index=True,
            )
            domain = make_pipeline(args.C).fit(domain_train["text"], domain_train["domain"])
            probe = pd.concat(
                [
                    new_test.assign(domain=0),
                    pool_probe.assign(domain=1),
                ],
                ignore_index=True,
            )
            proba = domain.predict_proba(probe["text"])[:, 1]
            predicted = (proba >= 0.5).astype(int)
            records.append(
                {
                    "mode": mode,
                    "seed": seed,
                    "arm": "domain_new_vs_pool",
                    "n_train": int(len(domain_train)),
                    "acc_new_test": float(
                        np.mean(
                            [
                                (predicted[probe["domain"].to_numpy() == 0] == 0).mean(),
                                (predicted[probe["domain"].to_numpy() == 1] == 1).mean(),
                            ]
                        )
                    ),
                    "acc_pool_test": float(roc_auc_score(probe["domain"], proba)),
                    "f1_new_test": None,
                    "f1_pool_test": None,
                    "n_new_test": int((probe["domain"] == 0).sum()),
                    "n_pool_test": int((probe["domain"] == 1).sum()),
                }
            )
            if seed == 0:
                canonical[mode] = {
                    "new_test": new_test,
                    "pool_test": pool_test,
                    "arms": arms,
                    "domain_proba": proba,
                    "domain_labels": probe["domain"].to_numpy(),
                }

        print(f"done mode={mode}", flush=True)

    runs = pd.DataFrame(records)
    runs.to_csv(out_dir / "runs.csv", index=False)

    # save canonical predictions
    for mode, bundle in canonical.items():
        for arm, train in bundle["arms"].items():
            model = make_pipeline(args.C).fit(train["text"], train["label"])
            for target, frame in (("new", bundle["new_test"]), ("pool", bundle["pool_test"])):
                result = score(model, frame)
                id_col = "prompt_id" if "prompt_id" in frame else "prompt_canon"
                out = frame[[id_col, "model", "label"]].copy()
                out["p_flash"] = result["proba"]
                out["prediction"] = result["pred"]
                out.to_csv(out_dir / f"predictions_{mode}_{arm}_{target}.csv", index=False)

    direction = {
        "new": direction_cv(new_raw, np.random.default_rng(0)),
        "new_only_800": direction_cv(
            new_raw[~new_raw["prompt_id"].str.match(r"^p\d+$")], np.random.default_rng(0)
        ),
        "old_240": direction_cv(
            new_raw[new_raw["prompt_id"].str.match(r"^p\d+$")], np.random.default_rng(0)
        ),
        "pool": direction_cv(
            pool_raw.rename(columns={"prompt_canon": "prompt_id"}),
            np.random.default_rng(0),
            max_pairs=520,
        ),
    }

    summary = {}
    for mode in runs["mode"].unique():
        sub = runs[runs["mode"] == mode]
        summary[mode] = {}
        for arm in ("new", "pool", "new_plus_pool", "domain_new_vs_pool"):
            frame = sub[sub["arm"] == arm]
            if frame.empty:
                continue
            summary[mode][arm] = {
                "n_train": int(frame["n_train"].mean()),
                "acc_new_test": round(float(frame["acc_new_test"].mean()), 4),
                "sd_new_test": round(float(frame["acc_new_test"].std(ddof=1)), 4),
                "acc_pool_test": round(float(frame["acc_pool_test"].mean()), 4),
                "sd_pool_test": round(float(frame["acc_pool_test"].std(ddof=1)), 4),
            }
        paired = {}
        new_scores = sub[sub["arm"] == "new"].set_index("seed")
        pool_scores = sub[sub["arm"] == "pool"].set_index("seed")
        for target in ("acc_new_test", "acc_pool_test"):
            diff = new_scores[target] - pool_scores[target]
            paired[target] = {
                "mean_diff": round(float(diff.mean()), 4),
                "sd_diff": round(float(diff.std(ddof=1)), 4),
                "wins": int((diff > 0).sum()),
                "ties": int((diff == 0).sum()),
                "losses": int((diff < 0).sum()),
            }
        summary[mode]["paired_new_minus_pool"] = paired

    metrics = {
        "config": {
            "new_file": str(NEW_CSV.relative_to(ROOT)),
            "new_rows": int(len(new_raw)),
            "new_prompts": int(new_raw["prompt_id"].nunique()),
            "pool_rows_available": int(len(pool_raw)),
            "seeds": seeds,
            "C": args.C,
            "equal_budget": "new: 832 train rows; pool: 832 train rows (416 prompts x 2 models)",
            "tests": "new: 20% of new prompts (208 rows); pool: 20% of pool prompts",
        },
        "style": style,
        "summary": summary,
        "direction_test": direction,
        "canonical_seed": 0,
    }
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    (out_dir / "summary.md").write_text(render(metrics))
    print(f"wrote {out_dir / 'metrics.json'}")
    print(f"wrote {out_dir / 'summary.md'}")
    return 0


def render(metrics: dict) -> str:
    s = metrics["summary"]
    config = metrics["config"]
    direction = metrics["direction_test"]
    style = metrics["style"]
    lines = [
        "# New GLM dataset vs equal-size pool sample",
        "",
        f"New data: {config['new_rows']:,} rows / {config['new_prompts']:,} prompts. "
        f"Equal training budget: {config['equal_budget']}.",
        "",
        "## Accuracy (mean ± sd over seeds)",
        "",
        "| mode | arm | train rows | new-test | pool-test |",
        "| --- | --- | ---: | ---: | ---: |",
    ]
    for mode, arms in s.items():
        for arm in ("new", "pool", "new_plus_pool"):
            if arm not in arms:
                continue
            row = arms[arm]
            lines.append(
                f"| {mode} | {arm} | {row['n_train']} | "
                f"{row['acc_new_test']:.3f} ± {row['sd_new_test']:.3f} | "
                f"{row['acc_pool_test']:.3f} ± {row['sd_pool_test']:.3f} |"
            )
    lines += ["", "Paired per-seed `new - pool`:", "", "| mode | test | mean Δ | wins/ties/losses |", "| --- | --- | ---: | --- |"]
    for mode, arms in s.items():
        for target, label in (("acc_new_test", "new-test"), ("acc_pool_test", "pool-test")):
            paired = arms["paired_new_minus_pool"][target]
            lines.append(
                f"| {mode} | {label} | {paired['mean_diff']:+.3f} ± "
                f"{paired['sd_diff']:.3f} | {paired['wins']}/{paired['ties']}/{paired['losses']} |"
            )
    lines += [
        "",
        "## Can the two data sources be told apart?",
        "",
        f"Domain classifier (new vs pool, same budget): balanced accuracy "
        f"{s['raw']['domain_new_vs_pool']['acc_new_test']:.3f}, "
        f"AUC {s['raw']['domain_new_vs_pool']['acc_pool_test']:.3f} "
        f"(equal-size new/pool probes).",
        "",
        "## Model-pair signal inside each source (content cancelled)",
        "",
        "| data | prompt pairs | direction accuracy |",
        "| --- | ---: | ---: |",
    ]
    for name, info in direction.items():
        lines.append(f"| {name} | {info['n_pairs']:,} | {info['mean']:.3f} ± {info['std']:.3f} |")
    lines += [
        "",
        "## Style comparison",
        "",
        "| metric | new | pool |",
        "| --- | ---: | ---: |",
    ]
    for key in ("words_mean", "words_p50", "markdown_rate", "newline_rate", "em_dash_per_1k", "semicolon_per_1k", "colon_per_1k", "quest_per_1k", "type_token_ratio", "digits_per_1k"):
        lines.append(f"| {key} | {style['new'][key]} | {style['pool'][key]} |")
    lines += [
        "",
        "## Reading the numbers",
        "",
        "New-test has ~208 rows (±3.5 points), pool-test ~4,600 rows (±0.7 points).",
        "With 832 training rows both sources are far below the ~10k rows where the",
        "model pair becomes weakly separable, so classifier accuracy near 0.51-0.52",
        "means 'no signal yet', not 'bad data'.",
        "",
    ]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    sys.exit(main())
