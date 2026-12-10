#!/usr/bin/env python3
"""External test on 30 held-out official prompt groups (glm-5.3 / glm-5.3-flash).

The competition's ``test.csv`` has only 3 rows and no labels, so it cannot be
scored.  The labelled official data (``train.csv``) has 150 prompts x 2 GLM
models; this script holds out 30 of those prompt groups (60 rows, 30 per class)
and evaluates models trained on the self-made / pool data against them.

Arms (all evaluated on the same held-out official rows):

* ``new``            - the new GLM dataset, 1,040 rows
* ``pool``           - an equal-size open-pool sample (520 prompts x 2 models)
* ``new_plus_pool``  - both, 2,080 rows
* ``official_only``  - the remaining 120 official prompt groups (240 rows)

Repeated over 10 random official holdouts.  The 3-row official test set is also
scored (predictions only; it has no labels) as a sanity check.

Usage
-----
    python3 evaluate_on_official.py
    python3 evaluate_on_official.py --seeds 5
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, recall_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
from compare_new_vs_pool import (  # noqa: E402
    GLM_MODELS,
    equal_pool_sample,
    load_new,
    load_pool,
    make_pipeline,
)

ROOT = Path(__file__).resolve().parent
OFFICIAL_TEST = Path("/tmp/ntl_test/test.csv")
N_TEST_PROMPTS = 30


def official_glm() -> pd.DataFrame:
    frame = pd.read_csv(ROOT / "train.csv")
    frame = frame[frame["model"].isin(GLM_MODELS)].copy()
    frame["label"] = (frame["model"] == "glm-5.3-flash").astype(int)
    return frame


def score_model(model, frame: pd.DataFrame) -> dict:
    proba = model.predict_proba(frame["text"])[:, 1]
    pred = (proba >= 0.5).astype(int)
    y = frame["label"]
    return {
        "accuracy": float(accuracy_score(y, pred)),
        "macro_f1": float(f1_score(y, pred, average="macro")),
        "recall_glm_5_3": float(recall_score(y, pred, pos_label=0)),
        "recall_glm_5_3_flash": float(recall_score(y, pred, pos_label=1)),
        "n": int(len(frame)),
        "proba": proba,
        "pred": pred,
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, default=10)
    parser.add_argument("--C", type=float, default=1.0)
    parser.add_argument("--out", type=Path, default=ROOT / "artifacts" / "official_test")
    args = parser.parse_args(argv)

    out_dir = args.out
    out_dir.mkdir(parents=True, exist_ok=True)

    official = official_glm()
    new = load_new(normalize=False)
    pool = load_pool(normalize=False)
    prompts = official["prompt_id"].unique()
    print(
        f"official GLM rows {len(official)} / prompts {len(prompts)}; "
        f"new {len(new)}; pool {len(pool)}"
    )

    records = []
    for seed in range(args.seeds):
        rng = np.random.default_rng(seed)
        test_prompts = set(
            rng.choice(prompts, size=N_TEST_PROMPTS, replace=False)
        )
        test = official[official["prompt_id"].isin(test_prompts)].copy()
        train_official = official[~official["prompt_id"].isin(test_prompts)].copy()

        pool_sample = equal_pool_sample(
            pool, new["prompt_id"].nunique(), rng
        )
        arms = {
            "official_only": train_official,
            "official_plus_new": pd.concat([train_official, new], ignore_index=True),
            "official_plus_pool": pd.concat([train_official, pool_sample], ignore_index=True),
            "new": new,
            "pool": pool_sample,
        }
        for arm, train in arms.items():
            model = make_pipeline(args.C).fit(train["text"], train["label"])
            result = score_model(model, test)
            records.append(
                {
                    "seed": seed,
                    "arm": arm,
                    "n_train": int(len(train)),
                    "n_test": result["n"],
                    "accuracy": result["accuracy"],
                    "macro_f1": result["macro_f1"],
                    "recall_glm_5_3": result["recall_glm_5_3"],
                    "recall_glm_5_3_flash": result["recall_glm_5_3_flash"],
                }
            )
        print(f"seed {seed}: done", flush=True)

    runs = pd.DataFrame(records)
    runs.to_csv(out_dir / "runs.csv", index=False)

    summary = {}
    for arm, frame in runs.groupby("arm"):
        summary[arm] = {
            "n_train": int(frame["n_train"].iloc[0]),
            "accuracy": round(float(frame["accuracy"].mean()), 4),
            "sd": round(float(frame["accuracy"].std(ddof=1)), 4),
            "macro_f1": round(float(frame["macro_f1"].mean()), 4),
            "recall_glm_5_3": round(float(frame["recall_glm_5_3"].mean()), 4),
            "recall_glm_5_3_flash": round(float(frame["recall_glm_5_3_flash"].mean()), 4),
        }

    paired = {}
    base = runs[runs["arm"] == "new"].set_index("seed")["accuracy"]
    for arm in ("official_plus_new", "official_plus_pool", "official_only", "pool"):
        other = runs[runs["arm"] == arm].set_index("seed")["accuracy"]
        diff = other - base
        paired[f"{arm} - new"] = {
            "mean_diff": round(float(diff.mean()), 4),
            "sd_diff": round(float(diff.std(ddof=1)), 4),
            "wins": int((diff > 0).sum()),
            "ties": int((diff == 0).sum()),
            "losses": int((diff < 0).sum()),
        }

    # predictions on the 3-row official test set (unlabelled)
    test3 = None
    if OFFICIAL_TEST.exists():
        test3 = pd.read_csv(OFFICIAL_TEST)
        predictions = test3[["id", "text"]].copy()
        models = {}
        for arm, train in {
            "new": new,
            "pool": equal_pool_sample(pool, new["prompt_id"].nunique(), np.random.default_rng(0)),
            "official_only": official,
        }.items():
            model = make_pipeline(args.C).fit(train["text"], train["label"])
            predictions[f"p_flash_{arm}"] = model.predict_proba(test3["text"])[:, 1]
        predictions.to_csv(out_dir / "official_test_rows_predictions.csv", index=False)

    metrics = {
        "config": {
            "task": "glm-5.3 vs glm-5.3-flash",
            "test": f"{N_TEST_PROMPTS} held-out official prompt groups (60 rows)",
            "arms": {
                "official_only": "remaining 120 official prompt groups (240 rows)",
                "official_plus_new": "official 240 + self-made 1,040",
                "official_plus_pool": "official 240 + pool sample 1,040",
                "new": "self-made 1,040 rows only",
                "pool": "pool sample 1,040 rows only",
            },
            "seeds": list(range(args.seeds)),
            "C": args.C,
            "official_test_note": "competition test.csv has 3 unlabelled rows; not scorable",
        },
        "summary": summary,
        "paired": paired,
        "official_test_predictions": (
            predictions.to_dict(orient="records") if test3 is not None else None
        ),
    }
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    (out_dir / "summary.md").write_text(render(metrics))
    print(f"wrote {out_dir / 'metrics.json'}")
    print(f"wrote {out_dir / 'summary.md'}")
    return 0


def render(metrics: dict) -> str:
    s = metrics["summary"]
    lines = [
        "# External test: 30 held-out official prompt groups",
        "",
        "Test = 30 of the 150 official GLM prompt groups (60 rows, 30 per class),",
        "repeated over seeds. The competition `test.csv` itself has 3 unlabelled",
        "rows, so it cannot be scored.",
        "",
        "| arm | train rows | accuracy | macro F1 | glm-5.3 recall | flash recall |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for arm in ("official_only", "official_plus_new", "official_plus_pool", "new", "pool"):
        row = s[arm]
        lines.append(
            f"| {arm} | {row['n_train']} | {row['accuracy']:.3f} ± {row['sd']:.3f} | "
            f"{row['macro_f1']:.3f} | {row['recall_glm_5_3']:.3f} | "
            f"{row['recall_glm_5_3_flash']:.3f} |"
        )
    lines += [
        "",
        "Paired per-seed differences (against `new`, i.e. self-made only):",
        "",
        "| comparison | mean Δ | wins/ties/losses |",
        "| --- | ---: | --- |",
    ]
    for name, info in metrics["paired"].items():
        lines.append(
            f"| {name} | {info['mean_diff']:+.3f} ± {info['sd_diff']:.3f} | "
            f"{info['wins']}/{info['ties']}/{info['losses']} |"
        )
    lines += [
        "",
        "With 60 test rows one split has a binomial 95% interval of about ±12.6",
        "points; the seed mean is more stable but differences of a few points are",
        "not meaningful. A value near 0.50 means the pair is not separable at this",
        "training size.",
        "",
    ]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    sys.exit(main())
