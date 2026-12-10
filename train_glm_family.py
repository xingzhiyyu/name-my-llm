#!/usr/bin/env python3
"""Small GLM-family classifier: glm-5.3 vs glm-5.3-flash.

Question: does adding the self-made GLM data to a slice of the original
train.csv improve a small text classifier that tells the two GLM models apart?

Protocol
--------
Task      binary, label 1 = glm-5.3-flash, 0 = glm-5.3.
Training  240 rows = 120 train.csv rows (60 prompt pairs) + 120 self-made rows
          (60 prompt pairs).  Every arm is balanced 120/120.
Validation 30 rows = 15 held-out self-made prompt pairs, never seen in training.
Baseline  the same 120 train.csv rows without the self-made data, so the two
          arms differ only in the extra 120 self-made rows.
Extra arm 120 train.csv rows + all remaining self-made rows (330 total), to see
          whether throwing away 90 self-made rows costs anything.

Splits are prompt-disjoint: a prompt id used for validation never appears in
training.  train.csv and the self-made banks are different prompt pools, so no
prompt text is shared between the sources.  Prompt ids are only grouping keys,
never features.  Because one 30-row split is noisy, everything is repeated over
seeds and the paired per-seed differences are reported.

``--normalize`` additionally strips markdown/whitespace formatting that only the
self-made responses contain (train.csv is already normalized), as a sensitivity
check on that source artifact.

Usage
-----
    python3 train_glm_family.py
    python3 train_glm_family.py --repeats 5 --out artifacts/glm_family_quick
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
SEED = 42
ROOT = Path(__file__).resolve().parent
TRAIN_CSV = ROOT / "train.csv"
SYNTH_CSV = ROOT / "data_sources" / "glm/batches/glm_prompt_bank.csv"

ARMS = ("without_self_made", "with_self_made", "with_self_made_all")


# --------------------------------------------------------------------------- #
# data
# --------------------------------------------------------------------------- #
def normalize_text(text: str) -> str:
    """Collapse markdown/line-break formatting into plain single-paragraph text."""

    text = re.sub(r"(?m)^#{1,6}\s*", "", text)          # headings
    text = re.sub(r"(?m)^\s*[-*+]\s+", "", text)        # bullets
    text = re.sub(r"\*{1,3}([^*]+)\*{1,3}", r"\1", text)  # emphasis
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def load_data(normalize: bool) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return ``(original, synthetic)`` with a binary ``label`` column."""
    original = pd.read_csv(TRAIN_CSV)
    synthetic = pd.read_csv(SYNTH_CSV).rename(columns={"response": "text"})

    for frame in (original, synthetic):
        missing = {"prompt_id", "text", "model"} - set(frame.columns)
        if missing:
            raise SystemExit(f"missing columns {sorted(missing)}")

    original = original[original["model"].isin(GLM_MODELS)].copy()
    synthetic = synthetic.copy()
    original["label"] = (original["model"] == "glm-5.3-flash").astype(int)
    synthetic["label"] = (synthetic["model"] == "glm-5.3-flash").astype(int)
    original["source"] = "train.csv"
    synthetic["source"] = "self-made"

    if normalize:
        original["text"] = original["text"].map(normalize_text)
        synthetic["text"] = synthetic["text"].map(normalize_text)
    return original, synthetic


# --------------------------------------------------------------------------- #
# model
# --------------------------------------------------------------------------- #
def make_pipeline(C: float = 1.0) -> Pipeline:
    """Word + character TF-IDF feeding a linear logistic classifier."""
    features = FeatureUnion(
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
    )
    return Pipeline(
        [
            ("features", features),
            (
                "classifier",
                LogisticRegression(C=C, max_iter=5_000, class_weight="balanced"),
            ),
        ]
    )


# --------------------------------------------------------------------------- #
# splits
# --------------------------------------------------------------------------- #
def sample_prompts(ids, k: int, rng: np.random.Generator, exclude=()) -> np.ndarray:
    available = np.array(sorted(set(ids) - set(exclude)))
    if len(available) < k:
        raise SystemExit(f"need {k} prompts, only {len(available)} available")
    return rng.choice(available, size=k, replace=False)


def rows_for(df: pd.DataFrame, prompts) -> pd.DataFrame:
    return df[df["prompt_id"].isin(prompts)]


def within_split(original: pd.DataFrame, synthetic: pd.DataFrame, rng):
    """One prompt-disjoint split: 30 validation rows, three training arms."""
    val_prompts = sample_prompts(synthetic["prompt_id"].unique(), 15, rng)
    syn_train_prompts = sample_prompts(
        synthetic["prompt_id"].unique(), 60, rng, exclude=val_prompts
    )
    orig_prompts = sample_prompts(original["prompt_id"].unique(), 60, rng)

    val = rows_for(synthetic, val_prompts).copy()
    base = rows_for(original, orig_prompts).copy()
    syn_rest = synthetic[~synthetic["prompt_id"].isin(val_prompts)].copy()

    arms = {
        "without_self_made": base,
        "with_self_made": pd.concat(
            [base, rows_for(synthetic, syn_train_prompts)], ignore_index=True
        ),
        "with_self_made_all": pd.concat([base, syn_rest], ignore_index=True),
    }
    return val, arms


# --------------------------------------------------------------------------- #
# evaluation
# --------------------------------------------------------------------------- #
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


def run(original, synthetic, seeds, C, mode) -> tuple[pd.DataFrame, dict]:
    records, canonical = [], {}
    for seed in seeds:
        rng = np.random.default_rng(seed)
        val, arms = within_split(original, synthetic, rng)
        for arm, train in arms.items():
            model = make_pipeline(C).fit(train["text"], train["label"])
            result = evaluate(model, val)
            records.append(
                {
                    "mode": mode,
                    "seed": int(seed),
                    "arm": arm,
                    "n_train": int(len(train)),
                    "n_val": result["n"],
                    "accuracy": result["accuracy"],
                    "macro_f1": result["macro_f1"],
                    "log_loss": result["log_loss"],
                    "recall_glm_5_3": result["recall_glm_5_3"],
                    "recall_glm_5_3_flash": result["recall_glm_5_3_flash"],
                }
            )
            if seed == SEED:
                canonical[arm] = {
                    "train": train,
                    "val": val,
                    "model": model,
                    "result": result,
                }
    return pd.DataFrame(records), canonical


def summarize(df: pd.DataFrame) -> dict:
    """Nested ``{arm: {metric: {mean, std, min, max, n_seeds}}}`` summary."""
    out: dict = {}
    for arm, frame in df.groupby("arm"):
        stats = {}
        for metric in ("accuracy", "macro_f1", "log_loss"):
            values = frame[metric]
            stats[metric] = {
                "mean": round(float(values.mean()), 4),
                "std": round(
                    float(values.std(ddof=1)) if len(values) > 1 else 0.0, 4
                ),
                "min": round(float(values.min()), 4),
                "max": round(float(values.max()), 4),
                "n_seeds": int(len(values)),
            }
        out[arm] = stats
    return out


def paired_differences(df: pd.DataFrame, arm_a: str, arm_b: str) -> dict:
    a = df[df["arm"] == arm_a].set_index("seed")["accuracy"]
    b = df[df["arm"] == arm_b].set_index("seed")["accuracy"]
    diff = (a - b).dropna()
    out = {
        "comparison": f"{arm_a} - {arm_b}",
        "mean_diff": round(float(diff.mean()), 4),
        "std_diff": round(float(diff.std(ddof=1)) if len(diff) > 1 else 0.0, 4),
        "wins": int((diff > 0).sum()),
        "ties": int((diff == 0).sum()),
        "losses": int((diff < 0).sum()),
    }
    try:
        from scipy.stats import wilcoxon

        if len(diff) >= 5 and diff.abs().sum() > 0:
            out["wilcoxon_p"] = round(float(wilcoxon(diff).pvalue), 4)
    except ImportError:  # pragma: no cover - scipy is optional
        pass
    return out


def grouped_cv_accuracy(df: pd.DataFrame, C: float = 1.0, folds: int = 5) -> dict:
    """Prompt-grouped CV: how separable is the pair with in-domain data only?"""
    accs = []
    for train_idx, test_idx in GroupKFold(n_splits=folds).split(
        df, df["label"], groups=df["prompt_id"]
    ):
        model = make_pipeline(C).fit(
            df["text"].iloc[train_idx], df["label"].iloc[train_idx]
        )
        pred = model.predict(df["text"].iloc[test_idx])
        accs.append(float(accuracy_score(df["label"].iloc[test_idx], pred)))
    return {"mean": round(float(np.mean(accs)), 4), "std": round(float(np.std(accs)), 4)}


def pair_direction_test(df: pd.DataFrame, C: float = 1.0, folds: int = 5) -> dict:
    """Within-prompt comparison: which of the two texts is glm-5.3?

    For every prompt the two responses are turned into one difference vector
    ``vec(glm-5.3) - vec(glm-5.3-flash)``, so shared prompt content cancels and
    only the style direction remains.  A classifier is trained on those
    difference vectors (both signs) from other prompts and asked for the sign on
    held-out prompts.  0.5 means the corpus has no consistent style direction.
    """
    from scipy.sparse import vstack

    vectorizer = make_pipeline(C).named_steps["features"]
    matrix = vectorizer.fit_transform(df["text"])
    pairs, rows = [], []
    by_prompt: dict = {}
    for i, (pid, model) in enumerate(zip(df["prompt_id"], df["model"])):
        by_prompt.setdefault(pid, {})[model] = i
    for pid, members in by_prompt.items():
        if len(members) == 2:
            pairs.append(pid)
            rows.append((members["glm-5.3"], members["glm-5.3-flash"]))
    if len(pairs) < folds:
        return {"accuracy": None, "n_pairs": len(pairs)}

    differences = vstack(
        [matrix[g] - matrix[f] for g, f in rows]
    ).toarray()
    labels = np.ones(len(pairs))
    correct = 0
    for train_idx, test_idx in GroupKFold(n_splits=folds).split(pairs, groups=pairs):
        x_train = np.vstack([differences[train_idx], -differences[train_idx]])
        y_train = np.concatenate([labels[train_idx], np.zeros(len(train_idx))])
        model = LogisticRegression(C=C, max_iter=5_000, class_weight="balanced")
        model.fit(x_train, y_train)
        correct += int((model.predict(differences[test_idx]) == 1).sum())
    return {"accuracy": round(correct / len(pairs), 4), "n_pairs": len(pairs)}


def length_baseline(df: pd.DataFrame) -> float:
    """Accuracy of a classifier that only sees word count (confound check)."""
    counts = df["text"].str.split().str.len().to_numpy().reshape(-1, 1)
    model = LogisticRegression().fit(counts, df["label"])
    return round(float(accuracy_score(df["label"], model.predict(counts))), 4)


def top_features(model: Pipeline, k: int = 12) -> dict:
    names = model.named_steps["features"].get_feature_names_out()
    coef = model.named_steps["classifier"].coef_[0]
    order = np.argsort(coef)
    return {
        "towards_glm-5.3": [str(names[i]) for i in order[:k]],
        "towards_glm-5.3-flash": [str(names[i]) for i in order[::-1][:k]],
        "n_features": int(len(names)),
    }


# --------------------------------------------------------------------------- #
# outputs
# --------------------------------------------------------------------------- #
def write_artifacts(sweep, canonicals, diagnostics, config, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    sweep.to_csv(out_dir / "sweep.csv", index=False)

    for mode, by_arm in canonicals.items():
        for arm, canonical in by_arm.items():
            result = canonical["result"]
            val = canonical["val"].copy()
            val["p_flash"] = result["proba"]
            val["prediction"] = result["pred"]
            val["correct"] = (val["prediction"] == val["label"]).astype(int)
            val.to_csv(
                out_dir / f"predictions_{mode}_{arm}.csv", index=False
            )
            (out_dir / f"confusion_{mode}_{arm}.json").write_text(
                json.dumps(
                    {
                        "labels": ["glm-5.3", "glm-5.3-flash"],
                        "confusion": result["confusion"],
                        "accuracy": result["accuracy"],
                        "macro_f1": result["macro_f1"],
                    },
                    indent=2,
                )
                + "\n"
            )

    metrics = {
        "config": config,
        "runs": {
            mode: {
                "summary": summarize(sweep[sweep["mode"] == mode]),
                "paired": [
                    paired_differences(sweep[sweep["mode"] == mode], a, b)
                    for a, b in (
                        ("with_self_made", "without_self_made"),
                        ("with_self_made_all", "without_self_made"),
                    )
                ],
            }
            for mode in sweep["mode"].unique()
        },
        "diagnostics": diagnostics,
        "canonical_seed": SEED,
        "canonical": {
            mode: {
                arm: {
                    "n_train": int(len(c["train"])),
                    "accuracy": round(c["result"]["accuracy"], 4),
                    "macro_f1": round(c["result"]["macro_f1"], 4),
                    "confusion": c["result"]["confusion"],
                }
                for arm, c in by_arm.items()
            }
            for mode, by_arm in canonicals.items()
        },
        "top_features": {
            mode: {
                arm: top_features(c["model"]) for arm, c in by_arm.items()
            }
            for mode, by_arm in canonicals.items()
        },
    }
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    (out_dir / "summary.md").write_text(render_summary(metrics))
    return metrics


def render_summary(metrics: dict) -> str:
    lines = [
        "# GLM family classifier",
        "",
        "Generated by `train_glm_family.py`. Binary task: glm-5.3 vs",
        "glm-5.3-flash. Prompt-disjoint splits, 30 validation rows, repeated over",
        f"{len(metrics['config']['seeds'])} seeds.",
        "",
        "| mode | arm | train rows | accuracy (mean ± sd) | macro F1 |",
        "| --- | --- | ---: | ---: | ---: |",
    ]
    for mode in metrics["runs"]:
        for arm in ARMS:
            stats = metrics["runs"][mode]["summary"].get(arm)
            if not stats:
                continue
            lines.append(
                f"| {mode} | {arm} | {_train_rows(metrics, mode, arm)} | "
                f"{stats['accuracy']['mean']:.3f} ± {stats['accuracy']['std']:.3f} | "
                f"{stats['macro_f1']['mean']:.3f} ± {stats['macro_f1']['std']:.3f} |"
            )
    lines += [
        "",
        "## Paired per-seed differences",
        "",
        "| mode | comparison | mean Δ accuracy | wins/ties/losses | Wilcoxon p |",
        "| --- | --- | ---: | --- | ---: |",
    ]
    for mode, run in metrics["runs"].items():
        for c in run["paired"]:
            p = f"{c['wilcoxon_p']:.3f}" if "wilcoxon_p" in c else "n/a"
            lines.append(
                f"| {mode} | {c['comparison']} | {c['mean_diff']:+.3f} ± "
                f"{c['std_diff']:.3f} | {c['wins']}/{c['ties']}/{c['losses']} | {p} |"
            )
    d = metrics["diagnostics"]
    lines += [
        "",
        "## Are the two GLM models separable at all?",
        "",
        "Prompt-grouped 5-fold CV on each source, and a within-prompt paired",
        "test (same prompt, which of the two texts is glm-5.3?) which removes",
        "content as a confound.",
        "",
    ]
    for mode, diag in d.items():
        lines += [
            f"### {mode} text",
            "",
            "| check | train.csv | self-made |",
            "| --- | ---: | ---: |",
            f"| grouped CV accuracy | {diag['grouped_cv']['train.csv']} | "
            f"{diag['grouped_cv']['self-made']} |",
            f"| within-prompt pair direction | "
            f"{diag['pair_direction']['train.csv']} | "
            f"{diag['pair_direction']['self-made']} |",
            f"| word-count-only accuracy | {diag['length_only']['train.csv']} | "
            f"{diag['length_only']['self-made']} |",
            "",
        ]
    lines += [
        "A value near 0.5 means the feature space carries no usable signal about",
        "which of the two models wrote the text.",
        "",
        "## Reading the numbers",
        "",
        "Each split has 30 validation rows, so a single split's accuracy has a",
        "binomial 95% interval of roughly ±18 percentage points; the seed means",
        "narrow that, and the paired per-seed comparison removes split-to-split",
        "variation.  Differences of a few points between arms are therefore not",
        "evidence that one arm is better at telling the models apart.",
        "",
    ]
    return "\n".join(lines) + "\n"


def _train_rows(metrics: dict, mode: str, arm: str) -> str:
    canon = metrics["canonical"].get(mode, {}).get(arm)
    return str(canon["n_train"]) if canon else "?"


# --------------------------------------------------------------------------- #
# main
# --------------------------------------------------------------------------- #
def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeats", type=int, default=20, help="number of seeds")
    parser.add_argument("--C", type=float, default=1.0)
    parser.add_argument("--out", type=Path, default=ROOT / "artifacts" / "glm_family")
    args = parser.parse_args(argv)

    seeds = [SEED] + [s for s in range(args.repeats) if s != SEED]
    out_dir = args.out
    print(f"{len(seeds)} seeds, C={args.C}, out={out_dir}")

    sweeps, canonicals, diagnostics = [], {}, {}
    for mode, normalize in (("raw", False), ("normalized", True)):
        original, synthetic = load_data(normalize)
        sweep, canonical = run(original, synthetic, seeds, args.C, mode)
        sweeps.append(sweep)
        canonicals[mode] = canonical
        diagnostics[mode] = {
            "grouped_cv": {
                "train.csv": grouped_cv_accuracy(original)["mean"],
                "self-made": grouped_cv_accuracy(synthetic)["mean"],
            },
            "pair_direction": {
                "train.csv": pair_direction_test(original)["accuracy"],
                "self-made": pair_direction_test(synthetic)["accuracy"],
            },
            "length_only": {
                "train.csv": length_baseline(original),
                "self-made": length_baseline(synthetic),
            },
        }
        print(f"\n== {mode}")
        print(
            sweep.groupby("arm")[["accuracy", "macro_f1"]]
            .agg(["mean", "std"])
            .round(4)
            .to_string()
        )
        print("diagnostics:", json.dumps(diagnostics[mode]["grouped_cv"]))

    sweep = pd.concat(sweeps, ignore_index=True)
    config = {
        "task": "glm-5.3 (label 0) vs glm-5.3-flash (label 1)",
        "seeds": [int(s) for s in seeds],
        "C": args.C,
        "features": "char_wb 2-5 TF-IDF (50k) + word 1-2 TF-IDF (30k)",
        "classifier": "LogisticRegression(class_weight=balanced)",
        "validation": "30 rows = 15 held-out self-made prompt pairs",
        "training": "240 rows = 120 train.csv (60/60) + 120 self-made (60/60)",
        "baseline": "the same 120 train.csv rows, no self-made data",
        "split_rule": "prompt-disjoint; prompt ids are grouping keys only",
        "source_note": (
            "train.csv text has no newlines/markdown; self-made responses keep "
            "headings, bullets, emphasis and paragraph breaks (42/240 with "
            "newlines, 34/240 with markdown), hence the normalized sensitivity run"
        ),
    }
    metrics = write_artifacts(sweep, canonicals, diagnostics, config, out_dir)
    print(f"\nwrote {out_dir / 'metrics.json'}")
    print(f"wrote {out_dir / 'summary.md'}")
    for mode, run_info in metrics["runs"].items():
        for c in run_info["paired"]:
            print(
                f"{mode}: {c['comparison']} mean Δ accuracy {c['mean_diff']:+.3f} "
                f"(wins/ties/losses {c['wins']}/{c['ties']}/{c['losses']})"
            )
    return 0


if __name__ == "__main__":
    sys.exit(main())
