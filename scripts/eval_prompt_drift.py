#!/usr/bin/env python3
"""Evaluate distribution drift AUROC between imitated 200 prompts and ntl_train_prompts_150_jitter_glm.csv."""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp
from sklearn.feature_extraction.text import TfidfVectorizer

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from compare_batches_overview import cv_domain, prompt_row  # noqa: E402

REF_CSV = ROOT / "data_sources" / "prompts/train_recon/ntl_train_prompts_150_jitter_glm.csv"
NEW_CSV = ROOT / "data_sources" / "prompts/imitated/ntl_prompts_imitated_200_jitter_glm.csv"
OUT_DIR = ROOT / "artifacts" / "imitated_200_prompt_drift"

SUFFIX_RE = re.compile(r"\s*Write a single paragraph of about \d+ words, with no title or headings\.\s*$")


def strip_suffix(text: str) -> str:
    return re.sub(r"\s+", " ", SUFFIX_RE.sub("", str(text))).strip()


def nn_cosine(queries: list[str], refs: list[str]) -> tuple[float, float, float]:
    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=1, sublinear_tf=True)
    R = vec.fit_transform(refs)
    Q = vec.transform(queries)
    sims = (Q @ R.T).toarray()
    best = sims.max(axis=1)
    best_idx = sims.argmax(axis=1)
    return float(best.mean()), float(np.quantile(best, 0.95)), float(best.max()), best, best_idx


def main() -> int:
    ref = pd.read_csv(REF_CSV)
    new = pd.read_csv(NEW_CSV)
    ref_core = ref["prompt"].map(strip_suffix).tolist()
    new_core = new["prompt"].map(strip_suffix).tolist()

    # Full prompt and core prompt domain AUROC across 3 CV seeds
    full_runs = [cv_domain(new["prompt"].tolist(), ref["prompt"].tolist(), mode="full", folds=5, seed=s) for s in range(3)]
    core_runs = [cv_domain(new_core, ref_core, mode="full", folds=5, seed=s) for s in range(3)]
    func_runs = [cv_domain(new_core, ref_core, mode="funcwords", folds=5, seed=s) for s in range(3)]

    # Balanced-count (150 vs 150) check as well
    rng = np.random.default_rng(0)
    idx_150 = rng.choice(len(new), size=len(ref), replace=False)
    bal_full = [cv_domain([new["prompt"].iloc[i] for i in idx_150], ref["prompt"].tolist(), mode="full", folds=5, seed=s) for s in range(3)]
    bal_core = [cv_domain([new_core[i] for i in idx_150], ref_core, mode="full", folds=5, seed=s) for s in range(3)]

    ks_res = ks_2samp(ref["target_words"].to_numpy(), new["target_words"].to_numpy())
    nn_mean, nn_p95, nn_max, best_sims, best_idx = nn_cosine(new_core, ref_core)

    def summarize_surface(cores: list[str], tw: pd.Series) -> dict:
        rows = pd.DataFrame([prompt_row(c) for c in cores])
        s = pd.Series(cores)
        return {
            "n": len(cores),
            "words_core_mean": float(rows["words_core"].mean()),
            "words_core_std": float(rows["words_core"].std()),
            "starts_verb": float(rows["starts_verb"].mean()),
            "ends_question": float(rows["ends_question"].mean()),
            "clauses_mean": float(rows["clauses"].mean()),
            "has_parens": float(s.str.contains(r"\(").mean()),
            "has_emdash": float(s.str.contains("—").mean()),
            "has_single_quote": float(s.str.contains("'").mean()),
            "has_slash": float(s.str.contains("/").mean()),
            "target_words_mean": float(tw.mean()),
            "target_words_median": float(tw.median()),
            "target_words_std": float(tw.std()),
        }

    top_pairs_idx = np.argsort(-best_sims)[:5]
    closest_examples = [
        {
            "sim": float(best_sims[i]),
            "new_id": str(new["prompt_id"].iloc[i]),
            "new_core": new_core[i],
            "ref_id": str(ref["prompt_id"].iloc[best_idx[i]]),
            "ref_core": ref_core[best_idx[i]],
        }
        for i in top_pairs_idx
    ]

    metrics = {
        "full_prompt_auroc_3seed_mean": float(np.mean([r[1] for r in full_runs])),
        "full_prompt_bacc_3seed_mean": float(np.mean([r[0] for r in full_runs])),
        "core_prompt_auroc_3seed_mean": float(np.mean([r[1] for r in core_runs])),
        "core_prompt_bacc_3seed_mean": float(np.mean([r[0] for r in core_runs])),
        "core_funcwords_auroc_3seed_mean": float(np.mean([r[1] for r in func_runs])),
        "balanced_150_full_auroc_mean": float(np.mean([r[1] for r in bal_full])),
        "balanced_150_core_auroc_mean": float(np.mean([r[1] for r in bal_core])),
        "target_words_ks_stat": float(ks_res.statistic),
        "target_words_ks_p": float(ks_res.pvalue),
        "nn_cosine_mean": nn_mean,
        "nn_cosine_p95": nn_p95,
        "nn_cosine_max": nn_max,
        "surface_ref": summarize_surface(ref_core, ref["target_words"]),
        "surface_new": summarize_surface(new_core, new["target_words"]),
        "closest_examples": closest_examples,
    }

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2, ensure_ascii=False))
    print(json.dumps({k: v for k, v in metrics.items() if k != "closest_examples"}, indent=2, ensure_ascii=False))
    print("\nClosest 5 prompt pairs (cosine check):")
    for ex in closest_examples:
        print(f"  sim={ex['sim']:.3f} | {ex['new_id']} vs {ex['ref_id']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
