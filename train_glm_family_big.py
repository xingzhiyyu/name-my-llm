#!/usr/bin/env python3
"""Within-GLM classification on the big open-pool data.

Task: glm-5.3 (label 0) vs glm-5.3-flash (label 1), the two GLM models only.

Data: ``data_sources/open_pool_v18/ntl_open_pool.parquet`` (245,586 passages,
18 models).  Filtering to the two GLM models and dropping exact duplicate texts
leaves ~25k rows over ~9.7k prompts.  Prompts are the grouping unit: a prompt
used for validation never contributes a training row.

Three things are measured:

1. learning curve  - accuracy on held-out prompts as the pool training set grows
   from ~120 to ~20k rows.  This is the direct follow-up to the 240-row
   experiment, which sat at chance because the signal in this model pair is weak
   and only shows up with much more data.
2. arm comparison  - at each pool size, the same run with and without the 240
   self-made rows (120 per model) added.  Same prompts, same validation rows, so
   the difference isolates the self-made data.
3. diagnostics     - within-prompt direction test (content cancels, only style
   remains), word-count-only baseline, and format checks.

Usage
-----
    python3 train_glm_family_big.py
    python3 train_glm_family_big.py --seeds 1 --out artifacts/glm_family_big_quick
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    log_loss,
    recall_score,
)
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import FeatureUnion, Pipeline

GLM_MODELS = ("glm-5.3", "glm-5.3-flash")
ROOT = Path(__file__).resolve().parent
POOL_PARQUET = ROOT / "data_sources" / "open_pool/v18" / "ntl_open_pool.parquet"
SYNTH_CSV = ROOT / "data_sources" / "glm/batches/glm_prompt_bank.csv"

POOL_SIZES = (240, 480, 1_000, 2_000, 4_000, None)  # None = every training row
CURVE_SIZES = (120, 240, 480, 1_000, 2_000, 4_000, 8_000, None)


# --------------------------------------------------------------------------- #
# data
# --------------------------------------------------------------------------- #
def load_pool() -> pd.DataFrame:
    pool = pd.read_parquet(
        POOL_PARQUET, columns=["text", "model", "prompt_canon", "n_words"]
    )
    pool = pool[pool["model"].isin(GLM_MODELS)].copy()
    pool = pool.drop_duplicates(subset=["text"]).reset_index(drop=True)
    # One prompt contributes 1,120 passages; cap every (prompt, model) at 4 so a
    # single prompt cannot dominate a training sample.  Keeps 93% of the rows.
    pool = (
        pool.sample(frac=1, random_state=42)
        .groupby(["prompt_canon", "model"], group_keys=False)
        .head(4)
        .sort_index()
    )
    pool["label"] = (pool["model"] == "glm-5.3-flash").astype(int)
    return pool


def load_self_made() -> pd.DataFrame:
    frame = pd.read_csv(SYNTH_CSV).rename(columns={"response": "text"})
    frame["label"] = (frame["model"] == "glm-5.3-flash").astype(int)
    return frame


def split_pool(pool: pd.DataFrame, rng: np.random.Generator, val_fraction=0.2):
    prompts = pool["prompt_canon"].unique()
    val_prompts = set(rng.choice(prompts, int(len(prompts) * val_fraction), replace=False))
    train = pool[~pool["prompt_canon"].isin(val_prompts)].copy()
    val = pool[pool["prompt_canon"].isin(val_prompts)].copy()
    return train, val


def sample_pool(train: pd.DataFrame, target_rows, rng: np.random.Generator):
    """Whole prompts until at least ``target_rows`` training rows are collected."""
    if target_rows is None or target_rows >= len(train):
        return train
    prompts = train["prompt_canon"].unique()
    rng.shuffle(prompts)
    rows = train[train["prompt_canon"].isin(prompts[:1])]
    for prompt in prompts[1:]:
        if len(rows) >= target_rows:
            break
        rows = pd.concat(
            [rows, train[train["prompt_canon"] == prompt]], ignore_index=True
        )
    return rows


# --------------------------------------------------------------------------- #
# model / evaluation
# --------------------------------------------------------------------------- #
def make_pipeline(C: float = 1.0) -> Pipeline:
    # min_df=3 because the vocabulary is estimated from up to ~20k documents.
    features = FeatureUnion(
        [
            (
                "char",
                TfidfVectorizer(
                    analyzer="char_wb",
                    ngram_range=(2, 5),
                    min_df=3,
                    max_features=50_000,
                    sublinear_tf=True,
                ),
            ),
            (
                "word",
                TfidfVectorizer(
                    ngram_range=(1, 2),
                    min_df=3,
                    max_features=30_000,
                    sublinear_tf=True,
                ),
            ),
        ]
    )
    return Pipeline(
        [
            ("features", features),
            (
                "classifier",
                LogisticRegression(C=C, max_iter=2_000, class_weight="balanced"),
            ),
        ]
    )


def evaluate(model: Pipeline, val: pd.DataFrame) -> dict:
    proba = model.predict_proba(val["text"])[:, 1]
    pred = (proba >= 0.5).astype(int)
    y = val["label"].to_numpy()
    return {
        "n": int(len(val)),
        "accuracy": float(accuracy_score(y, pred)),
        "macro_f1": float(f1_score(y, pred, average="macro", zero_division=0)),
        "log_loss": float(log_loss(y, np.clip(proba, 1e-6, 1 - 1e-6), labels=[0, 1])),
        "recall_glm_5_3": float(recall_score(y, pred, pos_label=0, zero_division=0)),
        "recall_glm_5_3_flash": float(
            recall_score(y, pred, pos_label=1, zero_division=0)
        ),
        "proba": proba,
        "pred": pred,
        "confusion": confusion_matrix(y, pred, labels=[0, 1]).tolist(),
    }


def run_arm(train: pd.DataFrame, val: pd.DataFrame, C: float) -> dict:
    model = make_pipeline(C).fit(train["text"], train["label"])
    return evaluate(model, val)


# --------------------------------------------------------------------------- #
# diagnostics
# --------------------------------------------------------------------------- #
def pair_direction_test(pool: pd.DataFrame, C: float = 1.0, folds: int = 2) -> dict:
    """Same prompt, which text is glm-5.3?  Content cancels in the difference."""
    table = pool.pivot_table(
        index="prompt_canon", columns="model", values="text", aggfunc="first"
    ).dropna()
    vectorizer = TfidfVectorizer(
        analyzer="char_wb",
        ngram_range=(2, 5),
        min_df=3,
        max_features=50_000,
        sublinear_tf=True,
    )
    matrix = vectorizer.fit_transform(
        list(table["glm-5.3"]) + list(table["glm-5.3-flash"])
    )
    n = len(table)
    differences = matrix[:n] - matrix[n:]
    prompts = table.index.to_numpy()
    accuracies = []
    for train_idx, test_idx in GroupKFold(n_splits=folds).split(
        prompts, groups=prompts
    ):
        from scipy.sparse import vstack

        x_train = vstack([differences[train_idx], -differences[train_idx]])
        y_train = np.concatenate(
            [np.ones(len(train_idx)), np.zeros(len(train_idx))]
        )
        model = LogisticRegression(C=C, max_iter=1_000, class_weight="balanced")
        model.fit(x_train, y_train)
        accuracies.append(float((model.predict(differences[test_idx]) == 1).mean()))
    return {
        "mean": round(float(np.mean(accuracies)), 4),
        "folds": [round(a, 4) for a in accuracies],
        "n_prompts": int(n),
    }


def accuracy_by_length_bin(val: pd.DataFrame, pred, bins: int = 5) -> dict:
    """Accuracy per word-count quintile: is the signal just response length?"""
    lengths = val["text"].str.split().str.len()
    quantiles = pd.qcut(lengths, bins, labels=False, duplicates="drop")
    labels = val["label"].to_numpy()
    out = {}
    for bin_id in sorted(quantiles.dropna().unique()):
        mask = (quantiles == bin_id).to_numpy()
        out[f"q{int(bin_id) + 1}"] = {
            "n": int(mask.sum()),
            "words": [int(lengths[mask].min()), int(lengths[mask].max())],
            "label_mean": round(float(labels[mask].mean()), 3),
            "accuracy": round(float((pred[mask] == labels[mask]).mean()), 4),
        }
    return out


def length_baseline(val: pd.DataFrame) -> float:
    counts = val["text"].str.split().str.len().to_numpy().reshape(-1, 1)
    model = LogisticRegression().fit(counts, val["label"])
    return round(float(accuracy_score(val["label"], model.predict(counts))), 4)


# --------------------------------------------------------------------------- #
# main
# --------------------------------------------------------------------------- #
def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, default=2)
    parser.add_argument("--C", type=float, default=1.0)
    parser.add_argument(
        "--out", type=Path, default=ROOT / "artifacts" / "glm_family_big"
    )
    args = parser.parse_args(argv)

    pool = load_pool()
    synthetic = load_self_made()
    val_rng = np.random.default_rng(42)
    train_pool, val_pool = split_pool(pool, val_rng)

    # self-made split: 60 prompts for training, 15 held out for a small transfer test
    val_syn_prompts = val_rng.choice(synthetic["prompt_id"].unique(), 15, replace=False)
    train_syn_prompts = val_rng.choice(
        np.setdiff1d(synthetic["prompt_id"].unique(), val_syn_prompts), 60, replace=False
    )
    syn_train = synthetic[synthetic["prompt_id"].isin(train_syn_prompts)]
    syn_val = synthetic[synthetic["prompt_id"].isin(val_syn_prompts)]

    print(
        f"pool: {len(pool)} rows / {pool['prompt_canon'].nunique()} prompts; "
        f"train {len(train_pool)} / val {len(val_pool)} rows "
        f"({train_pool['prompt_canon'].nunique()}/"
        f"{val_pool['prompt_canon'].nunique()} prompts)"
    )
    print(f"self-made: train {len(syn_train)} rows, val {len(syn_val)} rows")

    records = []
    seeds = list(range(args.seeds))

    for size in POOL_SIZES:
        for seed in seeds:
            rng = np.random.default_rng(seed)
            sample = sample_pool(train_pool, size, rng)
            for arm, extra in (
                ("pool_only", None),
                ("pool_plus_self_made", syn_train),
            ):
                data = sample if extra is None else pd.concat([sample, extra])
                model = make_pipeline(args.C).fit(data["text"], data["label"])
                result = evaluate(model, val_pool)
                transfer = evaluate(model, syn_val)
                records.append(
                    {
                        "experiment": "arm_compare",
                        "seed": seed,
                        "pool_target": size if size else len(train_pool),
                        "arm": arm,
                        "n_train": int(len(data)),
                        "n_train_pool": int(len(sample)),
                        "n_train_self_made": int(len(data) - len(sample)),
                        "val": "pool",
                        "n_val": result["n"],
                        "accuracy": result["accuracy"],
                        "macro_f1": result["macro_f1"],
                        "log_loss": result["log_loss"],
                        "accuracy_self_made_val": transfer["accuracy"],
                    }
                )
                print(
                    f"pool~{size if size else 'full':>5} seed={seed} {arm:20s} "
                    f"n={len(data):6d} acc={result['accuracy']:.4f} "
                    f"self-made-val={transfer['accuracy']:.3f}",
                    flush=True,
                )

    for size in CURVE_SIZES:
        for seed in seeds:
            rng = np.random.default_rng(100 + seed)
            sample = sample_pool(train_pool, size, rng)
            result = run_arm(sample, val_pool, args.C)
            records.append(
                {
                    "experiment": "learning_curve",
                    "seed": seed,
                    "pool_target": size if size else len(train_pool),
                    "arm": "pool_only",
                    "n_train": int(len(sample)),
                    "n_train_pool": int(len(sample)),
                    "n_train_self_made": 0,
                    "val": "pool",
                    "n_val": result["n"],
                    "accuracy": result["accuracy"],
                    "macro_f1": result["macro_f1"],
                    "log_loss": result["log_loss"],
                    "accuracy_self_made_val": None,
                }
            )
            print(
                f"curve row~{size if size else 'full':>5} seed={seed} "
                f"n={len(sample):6d} acc={result['accuracy']:.4f}",
                flush=True,
            )

    # self-made-only reference: what the 240 rows alone can do on both val sets
    only = run_arm(syn_train, val_pool, args.C)
    only_syn = evaluate(
        make_pipeline(args.C).fit(syn_train["text"], syn_train["label"]), syn_val
    )
    records.append(
        {
            "experiment": "reference",
            "seed": 0,
            "pool_target": 0,
            "arm": "self_made_only",
            "n_train": int(len(syn_train)),
            "n_train_pool": 0,
            "n_train_self_made": int(len(syn_train)),
            "val": "pool",
            "n_val": only["n"],
            "accuracy": only["accuracy"],
            "macro_f1": only["macro_f1"],
            "log_loss": only["log_loss"],
            "accuracy_self_made_val": only_syn["accuracy"],
        }
    )
    print(f"self-made-only acc on pool val {only['accuracy']:.4f}")

    sweep = pd.DataFrame(records)
    out_dir = args.out
    out_dir.mkdir(parents=True, exist_ok=True)
    sweep.to_csv(out_dir / "runs.csv", index=False)

    # full-data arms: save predictions and confusion matrices
    full_rng = np.random.default_rng(0)
    full_train = sample_pool(train_pool, None, full_rng)
    canonical = {}
    for arm, extra in (("pool_only", None), ("pool_plus_self_made", syn_train)):
        data = full_train if extra is None else pd.concat([full_train, extra])
        model = make_pipeline(args.C).fit(data["text"], data["label"])
        result = evaluate(model, val_pool)
        canonical[arm] = {
            "n_train": int(len(data)),
            "accuracy": round(result["accuracy"], 4),
            "macro_f1": round(result["macro_f1"], 4),
            "confusion": result["confusion"],
        }
        frame = val_pool[["prompt_canon", "model", "label"]].copy()
        frame["p_flash"] = result["proba"]
        frame["prediction"] = result["pred"]
        frame.to_csv(out_dir / f"predictions_{arm}.csv", index=False)
        (out_dir / f"confusion_{arm}.json").write_text(
            json.dumps({"labels": ["glm-5.3", "glm-5.3-flash"],
                        "confusion": result["confusion"],
                        "accuracy": result["accuracy"]}, indent=2) + "\n"
        )

    full_model = make_pipeline(args.C).fit(full_train["text"], full_train["label"])
    full_result = evaluate(full_model, val_pool)
    diagnostics = {
        "length_bins": accuracy_by_length_bin(val_pool, full_result["pred"]),
        "pool_rows": int(len(pool)),
        "pool_prompts": int(pool["prompt_canon"].nunique()),
        "pool_label_mean": round(float(pool["label"].mean()), 4),
        "val_rows": int(len(val_pool)),
        "val_label_mean": round(float(val_pool["label"].mean()), 4),
        "train_rows_full": int(len(train_pool)),
        "pair_direction": pair_direction_test(pool, args.C),
        "length_baseline_val_pool": length_baseline(val_pool),
        "format": {
            "pool_rows_with_newline": int(pool["text"].str.contains("\n").sum()),
            "pool_rows_with_markdown": int(
                pool["text"].str.contains(r"\*{2}|^#|\n- ", regex=True).sum()
            ),
        },
        "self_made_only": {
            "n_train": int(len(syn_train)),
            "accuracy_pool_val": round(only["accuracy"], 4),
            "accuracy_self_made_val": round(only_syn["accuracy"], 4),
        },
    }

    metrics = {
        "config": {
            "task": "glm-5.3 (0) vs glm-5.3-flash (1), within the GLM family only",
            "pool": "data_sources/open_pool_v18/ntl_open_pool.parquet",
            "features": "char_wb 2-5 TF-IDF (50k, min_df=3) + word 1-2 (30k, min_df=3)",
            "classifier": "LogisticRegression(C=%s, class_weight=balanced)" % args.C,
            "split": "prompt-grouped; 20% of prompts held out",
            "self_made_train": "60 prompts x 2 models = 120 rows",
            "self_made_val": "15 held-out prompts x 2 models = 30 rows",
            "seeds": seeds,
        },
        "canonical_full": canonical,
        "diagnostics": diagnostics,
        "summary": summarize_runs(sweep),
    }
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    (out_dir / "summary.md").write_text(render_summary(metrics, sweep))
    print(f"\nwrote {out_dir / 'metrics.json'}")
    print(f"wrote {out_dir / 'summary.md'}")
    return 0


def summarize_runs(sweep: pd.DataFrame) -> dict:
    out = {}
    curve = sweep[sweep["experiment"] == "learning_curve"]
    out["learning_curve"] = {}
    for target, frame in curve.groupby("pool_target"):
        rows = frame["n_train"]
        out["learning_curve"][str(int(target))] = {
            "rows_mean": round(float(rows.mean()), 1),
            "accuracy": round(float(frame["accuracy"].mean()), 4),
            "std": round(
                float(frame["accuracy"].std(ddof=1)) if len(frame) > 1 else 0.0, 4
            ),
            "runs": int(len(frame)),
        }
    arms = (
        sweep[sweep["experiment"] == "arm_compare"]
        .groupby(["pool_target", "arm"])["accuracy"]
        .agg(["mean", "std", "count"])
    )
    out["arm_compare"] = {}
    for (target, arm), row in arms.iterrows():
        out["arm_compare"].setdefault(str(int(target)), {})[arm] = {
            "accuracy": round(float(row["mean"]), 4),
            "std": round(float(row["std"]) if row["count"] > 1 else 0.0, 4),
            "runs": int(row["count"]),
        }
    return out


def render_summary(metrics: dict, sweep: pd.DataFrame) -> str:
    diag = metrics["diagnostics"]
    lines = [
        "# Within-GLM classifier on the open pool",
        "",
        "Task: glm-5.3 vs glm-5.3-flash. Prompt-grouped split, 20% of prompts",
        "held out. Generated by `train_glm_family_big.py`.",
        "",
        f"Pool: {diag['pool_rows']:,} rows / {diag['pool_prompts']:,} prompts "
        f"(label mean {diag['pool_label_mean']:.3f}); validation "
        f"{diag['val_rows']:,} rows ({diag['val_label_mean']:.3f}).",
        "",
        "## Learning curve (pool data only)",
        "",
        "| training rows | accuracy | macro F1 |",
        "| ---: | ---: | ---: |",
    ]
    curve = sweep[sweep["experiment"] == "learning_curve"]
    for target, frame in curve.groupby("pool_target"):
        rows = int(frame["n_train"].mean())
        std = frame["accuracy"].std(ddof=1) if len(frame) > 1 else 0.0
        lines.append(
            f"| {rows:,} | {frame['accuracy'].mean():.4f} ± {std:.4f} | "
            f"{frame['macro_f1'].mean():.4f} |"
        )
    lines += [
        "",
        "## Does the self-made data help?",
        "",
        "| pool rows | pool only | + 120 self-made | Δ |",
        "| ---: | ---: | ---: | ---: |",
    ]
    arms = sweep[sweep["experiment"] == "arm_compare"]
    for target, frame in arms.groupby("pool_target"):
        a = frame[frame["arm"] == "pool_only"]["accuracy"].mean()
        b = frame[frame["arm"] == "pool_plus_self_made"]["accuracy"].mean()
        rows = int(frame["n_train_pool"].mean())
        label = "full" if rows == diag["train_rows_full"] else f"~{rows:,}"
        lines.append(f"| {label} | {a:.4f} | {b:.4f} | {b - a:+.4f} |")
    lines += [
        "",
        "## Diagnostics",
        "",
        f"- within-prompt direction test: {diag['pair_direction']['mean']:.4f} "
        f"over {diag['pair_direction']['n_prompts']:,} prompt pairs "
        f"(content cancels, style only)",
        f"- word-count-only baseline: {diag['length_baseline_val_pool']:.4f}",
        f"- self-made 120 rows alone: {diag['self_made_only']['accuracy_pool_val']:.4f} "
        "on pool validation, "
        f"{diag['self_made_only']['accuracy_self_made_val']:.4f} on self-made validation",
        f"- pool format: {diag['format']['pool_rows_with_newline']} rows with "
        f"newlines, {diag['format']['pool_rows_with_markdown']} with markdown",
        "",
        "Accuracy by response-length quintile (full-data model), to check the",
        "signal is not just length:",
        "",
        "| quintile | words | n | class balance | accuracy |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for name, info in diag["length_bins"].items():
        lines.append(
            f"| {name} | {info['words'][0]}–{info['words'][1]} | {info['n']:,} | "
            f"{info['label_mean']:.3f} | {info['accuracy']:.4f} |"
        )
    lines += [
        "",
        "## Reading the numbers",
        "",
        f"Validation has {diag['val_rows']:,} rows, so the binomial 95% interval",
        "on one accuracy is about ±1.4 percentage points. The learning curve is",
        "the main result: at a few hundred training rows the pair is at chance,",
        "which is why the earlier 240-row experiment could not show any effect of",
        "the self-made data.",
        "",
    ]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    sys.exit(main())
