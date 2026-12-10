"""Test whether official training folds can safely gate paired synthetic signal."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.metrics import log_loss
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler

from run_glm_drift import (
    DOMAINS, TextFeatures, classifier, fit_predict, load_data, masked_prefix,
    style_features,
)


def official_scores(x, source, official, test, label):
    raw = fit_predict(x, source, np.r_[official, test], label, pair=True)
    source_score = raw[:len(official)]
    scale = max(source_score.std(), 1e-8)
    normalized = ((raw - source_score.mean()) / scale).reshape(-1, 1)
    # Official examples can shrink or reverse an external direction.
    calibrated = classifier().fit(normalized[:len(official)], label[official])
    source_logit = calibrated.decision_function(normalized[len(official):])
    baseline = fit_predict(x, official, test, label)
    return baseline, source_logit


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pool-limit", type=int, default=4000)
    parser.add_argument("--style-only", action="store_true")
    args = parser.parse_args()
    frame, _ = load_data(Path.cwd(), args.pool_limit)
    y = frame.label.to_numpy()
    domain = frame.domain.to_numpy()
    texts = frame.text.to_numpy()
    masked = np.array([masked_prefix(t) for t in texts])
    style = style_features(texts)
    counts = {} if args.style_only else {"raw": TextFeatures(texts, "raw"),
              "masked_prefix": TextFeatures(masked, "masked_prefix")}
    indexes = {d: np.flatnonzero(domain == d).reshape(-1, 2) for d in DOMAINS}
    splits = {d: list(KFold(n_splits=5, shuffle=True, random_state=52).split(idx))
              for d, idx in indexes.items()}
    grid = np.array([0.0, 0.25, 0.5, 0.75, 1.0])
    results = []
    decisions = []
    ridge_choices = []
    for fold in range(5):
        train = {d: idx[splits[d][fold][0]].ravel() for d, idx in indexes.items()}
        test = indexes["official"][splits["official"][fold][1]].ravel()
        target = train["official"].reshape(-1, 2)
        source = np.r_[train["older"], train["latest"]]
        for kind in ["style"] if args.style_only else ["raw", "masked_prefix", "style"]:
            def score_split(fit, evaluate):
                extract = np.r_[fit, source, evaluate]
                if kind == "style":
                    x = StandardScaler().fit(style[fit]).transform(style[extract]).clip(-8, 8)
                else:
                    x = counts[kind].fit_on(np.r_[fit, source, train["pool"]], extract)
                fit_idx = np.arange(len(fit))
                source_idx = np.arange(len(fit), len(fit) + len(source))
                test_idx = np.arange(len(fit) + len(source), len(extract))
                return official_scores(x, source_idx, fit_idx, test_idx, y[extract])

            validation = []
            ridge_grid = [0.001, 0.01, 0.1, 1.0, 10.0]
            ridge_losses = np.zeros(len(ridge_grid))
            for a, b in KFold(n_splits=4, shuffle=True, random_state=11).split(target):
                inner, dev = target[a].ravel(), target[b].ravel()
                base, synthetic = score_split(inner, dev)
                validation.append((y[dev], base, synthetic))
                if kind == "style":
                    transform = StandardScaler().fit(style[inner])
                    fit_style = transform.transform(style[inner]).clip(-8, 8)
                    dev_style = transform.transform(style[dev]).clip(-8, 8)
                    for i, c in enumerate(ridge_grid):
                        est = classifier().set_params(C=c).fit(fit_style, y[inner])
                        ridge_losses[i] += len(dev) * log_loss(y[dev], est.predict_proba(dev_style))

            labels, bases, sources = [np.concatenate(parts) for parts in zip(*validation)]
            losses = np.array([log_loss(labels, expit((1 - a) * bases + a * sources))
                               for a in grid])
            chosen = grid[np.argmin(losses)]
            base, external = score_split(target.ravel(), test)
            scores = {
                "gated_synthetic": (1 - chosen) * base + chosen * external,
                "official_calibrated_synthetic": external,
            }
            if kind == "style":
                c = ridge_grid[np.argmin(ridge_losses)]
                train_indices = target.ravel()
                scaler = StandardScaler().fit(style[train_indices])
                fit_style = scaler.transform(style[train_indices]).clip(-8, 8)
                test_style = scaler.transform(style[test]).clip(-8, 8)
                control = classifier().set_params(C=c).fit(fit_style, y[train_indices])
                scores["official_tuned_ridge"] = control.decision_function(test_style)
                ridge_choices.append((fold, c))
            for arm, score in scores.items():
                results.extend((fold, kind, arm, int(i), float(s)) for i, s in zip(test, score))
            decisions.append((fold, kind, chosen, *losses))
            print(f"fold {fold + 1}/5 {kind} external blend={chosen}", flush=True)
    suffix = "_style" if args.style_only else ""
    pd.DataFrame(ridge_choices, columns=["fold", "C"]).to_csv("gated_ridge_choices.csv", index=False)
    pd.DataFrame(results, columns=["fold", "feature", "arm", "row", "score"]).join(
        frame[["prompt_id", "domain", "label"]], on="row").to_csv(f"gated_predictions{suffix}.csv", index=False)
    pd.DataFrame(decisions, columns=["fold", "feature", "source_weight",
                                    *[f"logloss_{a}" for a in grid]]).to_csv(
                                        f"gated_choices{suffix}.csv", index=False)


if __name__ == "__main__":
    main()
