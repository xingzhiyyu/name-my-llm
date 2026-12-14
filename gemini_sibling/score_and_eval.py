"""Feature extraction, 5-fold GroupKFold calibration, and mass-preserving fusion for Gemini-Flash ClassLM."""
import itertools
import json
from pathlib import Path

import numpy as np
from scipy.special import log_softmax, logsumexp, softmax
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, log_loss
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

CLASSES = ["gemini-3.6-flash", "gemini-3.7-flash", "gemini-3.8-flash"]
PREFIX_TMPL = "Model: {c}\n"
MAX_TEXT_TOKENS = 384
MIN_TEXT_TOKENS = 16


def extract_token_diff_features(lp: np.ndarray) -> np.ndarray:
    """lp: (3, T) float64 per-token log-probs under the 3 Gemini-Flash tags -> 39-dim feature vector."""
    assert lp.ndim == 2 and lp.shape[0] == 3 and lp.shape[1] >= 1
    D = lp - lp.mean(axis=0, keepdims=True)
    T = D.shape[1]
    best = D.argmax(axis=0)
    feats = []
    for c in range(3):
        d = D[c]
        feats.extend([
            float(d.mean()),
            float(d.std()),
            *[float(x) for x in np.percentile(d, [10, 25, 50, 75, 90])],
            float(d[:16].mean()),
            float(d[:32].mean()),
            float(d[:64].mean()),
            float(d[T // 2 :].mean()),
            float((best == c).mean()),
        ])
    for a, b in itertools.combinations(range(3), 2):
        e = lp[a] - lp[b]
        feats.append(float(e.mean() / (e.std() / np.sqrt(T) + 1e-6)))
    return np.asarray(feats, dtype=np.float64)


def fit_calibrated_head(X_tr: np.ndarray, y_tr: np.ndarray, groups_tr: np.ndarray, c_grid=(0.01, 0.03, 0.1, 0.3, 1.0)):
    """Select regularization C strictly via 5-fold prompt-grouped OOF log-loss on official train (360 rows)."""
    gkf = GroupKFold(n_splits=5)
    best_c, best_ll, best_oof = None, float("inf"), None
    for C in c_grid:
        oof = np.zeros((len(y_tr), 3), dtype=np.float64)
        for tr_i, va_i in gkf.split(X_tr, y_tr, groups_tr):
            sc = StandardScaler().fit(X_tr[tr_i])
            clf = LogisticRegression(C=C, max_iter=1000, random_state=42).fit(sc.transform(X_tr[tr_i]), y_tr[tr_i])
            oof[va_i] = clf.predict_proba(sc.transform(X_tr[va_i]))
        ll = float(log_loss(y_tr, np.clip(oof, 1e-12, 1.0), labels=[0, 1, 2]))
        if ll < best_ll:
            best_ll, best_c, best_oof = ll, C, oof

    sc_full = StandardScaler().fit(X_tr)
    clf_full = LogisticRegression(C=best_c, max_iter=1000, random_state=42).fit(sc_full.transform(X_tr), y_tr)
    head = {
        "format": "ntl-gemini-classlm-head-1",
        "classes": CLASSES,
        "prefix": PREFIX_TMPL,
        "max_text_tokens": MAX_TEXT_TOKENS,
        "best_C": float(best_c),
        "oof_ba": float(balanced_accuracy_score(y_tr, best_oof.argmax(axis=1))),
        "oof_logloss": float(best_ll),
        "mean": sc_full.mean_.tolist(),
        "scale": sc_full.scale_.tolist(),
        "coef": clf_full.coef_.tolist(),
        "intercept": clf_full.intercept_.tolist(),
    }
    return head, best_oof


def predict_head_proba(X: np.ndarray, head: dict) -> np.ndarray:
    z = ((X - np.asarray(head["mean"])) / np.asarray(head["scale"])) @ np.asarray(head["coef"]).T + np.asarray(
        head["intercept"]
    )
    return softmax(z, axis=1)


def apply_mass_preserving_sibling_blend(
    base_lp: np.ndarray,
    full_classes: list[str],
    row_indices: np.ndarray,
    sibling_p: np.ndarray,
    weight: float = 0.6,
) -> np.ndarray:
    """Keep total Gemini-Flash family probability mass unchanged; only redistribute inside the 3 siblings."""
    fam_cols = np.array([full_classes.index(c) for c in CLASSES], dtype=np.int64)
    out = log_softmax(np.asarray(base_lp, dtype=np.float64), axis=1)
    if len(row_indices) == 0:
        return out
    sub_lp = out[np.ix_(row_indices, fam_cols)]
    fam_mass_log = logsumexp(sub_lp, axis=1, keepdims=True)
    sib_lp = np.log(np.clip(sibling_p, 1e-12, 1.0))
    combined_within = log_softmax(sub_lp + weight * sib_lp, axis=1)
    out[np.ix_(row_indices, fam_cols)] = fam_mass_log + combined_within
    return log_softmax(out, axis=1)
