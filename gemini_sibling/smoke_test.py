"""Fast CPU unit tests verifying Gemini-Flash ClassLM data, feature math, OOF head, and mass-preserving blend."""
import ast
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import log_softmax, logsumexp

from gemini_sibling.score_and_eval import (
    CLASSES,
    apply_mass_preserving_sibling_blend,
    extract_token_diff_features,
    fit_calibrated_head,
    predict_head_proba,
)


def main():
    root = Path(__file__).resolve().parents[1]
    # 1. Syntax check train_clm.py
    ast.parse((root / "gemini_sibling/train_clm.py").read_text(encoding="utf-8"))

    # 2. Verify prepared data artifacts
    data_dir = root / "artifacts/gemini_sibling/data"
    gp = pd.read_parquet(data_dir / "gemini_pool.parquet")
    gt = pd.read_parquet(data_dir / "gemini_official_train.parquet")
    gv = pd.read_parquet(data_dir / "gemini_official_val.parquet")
    assert len(gp) == 31020 and len(gt) == 360 and len(gv) == 90
    assert len(set(gp.text) & set(gv.text)) == 0
    assert len(set(gt.prompt_id) & set(gv.prompt_id)) == 0

    # 3. Feature extraction math on synthetic (3, T) log-probs
    rng = np.random.default_rng(0)
    lp = rng.normal(-2.5, 0.5, size=(3, 120))
    lp[1] += 0.35
    f = extract_token_diff_features(lp)
    assert f.shape == (39,) and np.isfinite(f).all()
    assert f[12] > f[0] and f[12] > f[24], "Class 1 mean diff should dominate"

    # 4. 5-fold GroupKFold calibration on synthetic 360 rows
    X = rng.normal(0, 1, size=(360, 39))
    y = np.tile([0, 1, 2], 120)
    groups = np.repeat(np.arange(120), 3)
    X[y == 0, 0] += 2.5
    X[y == 1, 12] += 2.5
    X[y == 2, 24] += 2.5
    head, oof = fit_calibrated_head(X, y, groups)
    assert head["oof_ba"] > 0.75 and oof.shape == (360, 3)
    p = predict_head_proba(X[:10], head)
    assert np.allclose(p.sum(axis=1), 1.0, atol=1e-7)

    # 5. Mass-preserving blend check: total family mass must be strictly invariant!
    full_classes = sorted([
        "claude-fable-5", "claude-opus-4-6", "claude-opus-4-8", "claude-opus-5", "claude-sonnet-5",
        "gemini-3.1-pro-preview", "gemini-3.6-flash", "gemini-3.7-flash", "gemini-3.8-flash",
        "glm-5.3", "glm-5.3-flash", "gpt-5.5", "gpt-5.6-luna", "gpt-5.6-sol", "gpt-5.6-terra",
        "gpt-6-astra", "kimi-k3", "qwen3.8-max",
    ])
    base_lp = log_softmax(rng.normal(0, 1.2, size=(20, 18)), axis=1)
    fam_cols = [full_classes.index(c) for c in CLASSES]
    mass_before = np.exp(logsumexp(base_lp[:, fam_cols], axis=1))
    sel = np.array([0, 3, 7, 15])
    sib_p = np.array([[0.1, 0.8, 0.1], [0.7, 0.2, 0.1], [0.05, 0.05, 0.9], [0.3, 0.4, 0.3]])
    out_lp = apply_mass_preserving_sibling_blend(base_lp, full_classes, sel, sib_p, weight=0.6)
    mass_after = np.exp(logsumexp(out_lp[:, fam_cols], axis=1))
    assert np.allclose(mass_before, mass_after, atol=1e-7), "Family mass was not preserved!"
    assert np.allclose(np.exp(out_lp).sum(axis=1), 1.0, atol=1e-7)
    print("ALL GEMINI SIBLING UNIT TESTS PASSED!")


if __name__ == "__main__":
    main()
