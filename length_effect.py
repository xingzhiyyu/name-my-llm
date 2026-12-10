#!/usr/bin/env python3
"""How much does response length matter for the GLM-pair task?

Measures three things on the official GLM rows (300 rows, 150 prompts):

1. the length signal itself (same-prompt difference, AUC, length-only accuracy)
2. whether the self-made data's longer texts explain why it hurts when added to
   the 120 official prompt groups
3. length-only baselines trained on each data source

Everything is evaluated on 30 held-out official prompt groups (60 rows) over 20
random splits, same protocol as ``evaluate_on_official.py``.

Outputs ``artifacts/length_effect/``.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.pipeline import make_pipeline as make_std_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from compare_new_vs_pool import (  # noqa: E402
    equal_pool_sample,
    load_new,
    load_pool,
    make_pipeline,
)

GLM = ("glm-5.3", "glm-5.3-flash")
SEEDS = 20
N_TEST_PROMPTS = 30


def official_glm() -> pd.DataFrame:
    frame = pd.read_csv(ROOT / "train.csv")
    frame = frame[frame["model"].isin(GLM)].copy()
    frame["label"] = (frame["model"] == "glm-5.3-flash").astype(int)
    frame["nw"] = frame["text"].str.split().str.len()
    return frame


def attach_target_length(new: pd.DataFrame) -> pd.DataFrame:
    parts = [pd.read_csv(ROOT / "data_sources" / "prompts/batches/name_that_llm_prompts.csv")]
    for name in (
        "prompts/batches/ntl_prompts_120_219.csv",
        "prompts/batches/ntl_prompts_220_319.csv",
        "prompts/batches/ntl_prompts_320_519.csv",
    ):
        parts.append(pd.read_csv(ROOT / "data_sources" / name))
    prompts = pd.concat(parts).drop_duplicates("prompt_id")
    prompts["prompt_id"] = prompts["prompt_id"].astype(str)
    return new.merge(prompts[["prompt_id", "target_length"]], on="prompt_id", how="left")


def length_matched(new: pd.DataFrame, official: pd.DataFrame) -> pd.DataFrame:
    """Resample new rows so their length histogram follows the official one."""
    bins = np.arange(30, 280, 10)
    off_hist, _ = np.histogram(official["nw"], bins=bins)
    new_hist, _ = np.histogram(new["nw"], bins=bins)
    off_share = off_hist / off_hist.sum()
    new_share = new_hist / max(1, new_hist.sum())
    which = np.digitize(new["nw"], bins) - 1
    weights = np.array(
        [
            off_share[i] / new_share[i] if 0 <= i < len(new_share) and new_share[i] > 0 else 0.0
            for i in which
        ]
    )
    weights = weights / weights.sum()
    rng = np.random.default_rng(0)
    picks = rng.choice(len(new), size=len(new), replace=True, p=weights)
    return new.iloc[picks]


def holdout_accuracy(train_extra, official, seeds=SEEDS, use_length_only=False) -> dict:
    accs = []
    for seed in range(seeds):
        rng = np.random.default_rng(seed)
        test_prompts = rng.choice(official["prompt_id"].unique(), N_TEST_PROMPTS, replace=False)
        test = official[official["prompt_id"].isin(test_prompts)]
        train = official[~official["prompt_id"].isin(test_prompts)]
        if train_extra is not None:
            train = pd.concat([train, train_extra], ignore_index=True)
        if use_length_only:
            model = make_std_pipeline(
                StandardScaler(), LogisticRegression()
            ).fit(train["nw"].to_numpy().reshape(-1, 1), train["label"])
            pred = model.predict(test["nw"].to_numpy().reshape(-1, 1))
        else:
            model = make_pipeline(1.0).fit(train["text"], train["label"])
            pred = model.predict(test["text"])
        accs.append(float(accuracy_score(test["label"], pred)))
    return {
        "accuracy": round(float(np.mean(accs)), 4),
        "sd": round(float(np.std(accs)), 4),
    }


def main() -> int:
    official = official_glm()
    new = load_new(normalize=False)
    new["nw"] = new["text"].str.split().str.len()
    new = attach_target_length(new)
    pool = load_pool(normalize=False)
    pool["nw"] = pool["text"].str.split().str.len()

    pivot = official.pivot_table(index="prompt_id", columns="model", values="nw")
    within = pivot["glm-5.3-flash"] - pivot["glm-5.3"]

    pool_sample = equal_pool_sample(pool, new["prompt_id"].nunique(), np.random.default_rng(0))
    new_short = new[new["target_length"] <= 120]
    new_trunc = new.assign(text=new["text"].str.split().str[:115].str.join(" "))
    new_matched = length_matched(new, official)

    arms = {
        "official_only": holdout_accuracy(None, official),
        "official_plus_new_all": holdout_accuracy(new, official),
        "official_plus_new_trunc115": holdout_accuracy(new_trunc, official),
        "official_plus_new_short": holdout_accuracy(new_short, official),
        "official_plus_new_lenmatched": holdout_accuracy(new_matched, official),
        "official_plus_pool": holdout_accuracy(pool_sample, official),
    }
    length_only = {
        "train_new": holdout_accuracy(new, official, use_length_only=True),
        "train_pool": holdout_accuracy(pool_sample, official, use_length_only=True),
        "train_official_120": holdout_accuracy(None, official, use_length_only=True),
    }

    report = {
        "length_signal": {
            "official_mean_words": round(float(official["nw"].mean()), 1),
            "official_by_model": {
                model: round(float(official[official["model"] == model]["nw"].mean()), 1)
                for model in GLM
            },
            "same_prompt_flash_minus_glm_mean": round(float(within.mean()), 1),
            "flash_longer_share": round(float((within > 0).mean()), 3),
            "auc_word_count": round(float(roc_auc_score(official["label"], official["nw"])), 3),
            "new_mean_words": round(float(new["nw"].mean()), 1),
            "new_short_mean_words": round(float(new_short["nw"].mean()), 1),
            "new_truncated_mean_words": round(float(new_trunc["text"].str.split().str.len().mean()), 1),
            "new_lenmatched_mean_words": round(float(new_matched["nw"].mean()), 1),
            "new_lenmatched_rows": int(len(new_matched)),
        },
        "accuracy_30_official_prompt_groups": arms,
        "length_only": length_only,
    }
    out = ROOT / "artifacts" / "length_effect"
    out.mkdir(parents=True, exist_ok=True)
    (out / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")
    (out / "report.md").write_text(render(report))
    print(json.dumps(report, indent=2))
    return 0


def render(report: dict) -> str:
    length = report["length_signal"]
    arms = report["accuracy_30_official_prompt_groups"]
    only = report["length_only"]
    lines = [
        "# Length effect on the GLM-pair task",
        "",
        "## The length signal in the official data",
        "",
        f"- official mean {length['official_mean_words']} words "
        f"(glm-5.3 {length['official_by_model']['glm-5.3']}, "
        f"glm-5.3-flash {length['official_by_model']['glm-5.3-flash']})",
        f"- same prompt: flash minus glm-5.3 = "
        f"{length['same_prompt_flash_minus_glm_mean']:+} words, flash longer in "
        f"{length['flash_longer_share']:.1%} of prompts",
        f"- word count alone separates the classes with AUC "
        f"{length['auc_word_count']:.3f}",
        "",
        "## Does the self-made data's length explain the gap?",
        "",
        f"Self-made: {length['new_mean_words']} words on average; truncated to 115 -> "
        f"{length['new_truncated_mean_words']}; short-prompts subset -> "
        f"{length['new_short_mean_words']}; histogram-matched -> "
        f"{length['new_lenmatched_mean_words']} ({length['new_lenmatched_rows']} rows).",
        "",
        "| training set | accuracy | sd |",
        "| --- | ---: | ---: |",
    ]
    for name, info in arms.items():
        lines.append(f"| {name} | {info['accuracy']:.3f} | {info['sd']:.3f} |")
    lines += [
        "",
        "## Length-only baselines",
        "",
        "| trained on | accuracy | sd |",
        "| --- | ---: | ---: |",
    ]
    for name, info in only.items():
        lines.append(f"| {name} | {info['accuracy']:.3f} | {info['sd']:.3f} |")
    lines += [
        "",
        "If the self-made data hurt mainly because it is longer, truncating or",
        "histogram-matching it would recover most of the gap. Compare the rows",
        "above to see how much it actually recovers.",
        "",
    ]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    sys.exit(main())
