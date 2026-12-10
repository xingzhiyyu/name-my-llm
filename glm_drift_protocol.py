"""Compare the latest two prompt templates at equal training size."""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler

from run_glm_drift import (
    DOMAINS, TextFeatures, fit_predict, gpu_alignment, load_data,
    masked_prefix, style_features,
)


def main():
    frame, _ = load_data(Path.cwd(), 4000)
    prompt_text = pd.read_csv("prompts/batches/ntl_prompts_520_919.csv", dtype={"prompt_id": str})
    prompt_text["template"] = prompt_text.prompt.str.contains(
        "one self-contained paragraph of roughly 80-120 words", regex=False)
    template = prompt_text.set_index("prompt_id").template
    domain = frame.domain.to_numpy()
    y = frame.label.to_numpy()
    official = np.flatnonzero(domain == "official").reshape(-1, 2)
    latest = np.flatnonzero(domain == "latest").reshape(-1, 2)
    templated = template.loc[frame.iloc[latest[:, 0]].prompt_id.astype(str)].to_numpy()
    latest_splits = list(KFold(5, shuffle=True, random_state=52).split(latest))
    kept = np.r_[official.ravel(), latest.ravel()]
    texts = frame.iloc[kept].text.to_numpy()
    local_idx = pd.Series(np.arange(len(kept)), index=kept)
    style = style_features(texts)
    raw_counts = TextFeatures(texts, "raw")
    masked_counts = TextFeatures(np.array([masked_prefix(t) for t in texts]), "masked_prefix")
    rows = []
    probes = []
    all_style = style_features(frame.text)
    indexes = {d: np.flatnonzero(domain == d).reshape(-1, 2) for d in DOMAINS}
    splits = {d: list(KFold(5, shuffle=True, random_state=52).split(idx))
              for d, idx in indexes.items()}
    for fold, (train, test) in enumerate(KFold(5, shuffle=True, random_state=52).split(official)):
        target = local_idx.loc[official[train].ravel()].to_numpy()
        assess = local_idx.loc[official[test].ravel()].to_numpy()
        source_train = latest_splits[fold][0]
        subset_a = source_train[templated[source_train]]
        subset_b = source_train[~templated[source_train]]
        # Keep a common representation for all arms, masked using training folds only.
        features = {
            "raw": raw_counts.fit_on(np.r_[target, local_idx.loc[latest[source_train].ravel()]]),
            "masked_prefix": masked_counts.fit_on(
                np.r_[target, local_idx.loc[latest[source_train].ravel()]]),
            "style": StandardScaler().fit(style[target]).transform(style).clip(-8, 8),
        }
        for feature, x in features.items():
            base = fit_predict(x, target, assess, y[kept])
            options = {"protocol_official": base}
            for name, candidates in [("template", subset_a), ("scenario", subset_b)]:
                rng = np.random.default_rng(157 + fold)
                sample = rng.choice(candidates, len(subset_b), replace=False)
                src = local_idx.loc[latest[sample].ravel()].to_numpy()
                options[f"protocol_{name}"] = fit_predict(x, src, assess, y[kept])
                weights = np.r_[np.ones(len(target)), np.full(len(src), len(target) / len(src))]
                options[f"protocol_official_plus_{name}"] = fit_predict(
                    x, np.r_[target, src], assess, y[kept], weights)
            for arm, scores in options.items():
                rows.extend((fold, feature, arm, int(i), float(s))
                            for i, s in zip(kept[assess], scores))
        fit_by_domain = {d: idx[splits[d][fold][0]].ravel() for d, idx in indexes.items()}
        test_by_domain = {d: idx[splits[d][fold][1]].ravel() for d, idx in indexes.items()}
        official_fit = fit_by_domain["official"]
        dense = StandardScaler().fit(all_style[official_fit]).transform(all_style).clip(-8, 8)
        for mode in ["style", "mean", "coral"]:
            aligned = dense if mode == "style" else gpu_alignment(
                dense, fit_by_domain, test_by_domain, official_fit, mode, "cuda")
            for source in ["older", "latest", "pool"]:
                fit_idx = np.r_[official_fit, fit_by_domain[source]]
                test_idx = np.r_[test_by_domain["official"], test_by_domain[source]]
                is_source = (domain == source).astype(int)
                probe = HistGradientBoostingClassifier(
                    max_iter=80, max_leaf_nodes=12, min_samples_leaf=15,
                    l2_regularization=1, class_weight="balanced", random_state=52,
                ).fit(aligned[fit_idx], is_source[fit_idx])
                scores = probe.decision_function(aligned[test_idx])
                probes.extend((fold, f"{mode}_nonlinear", source, int(i), int(is_source[i]), float(z))
                              for i, z in zip(test_idx, scores))
        print(f"protocol fold {fold + 1}/5", flush=True)
    pd.DataFrame(rows, columns=["fold", "feature", "arm", "row", "score"]).join(
        frame[["prompt_id", "domain", "label"]], on="row"
    ).to_csv("protocol_predictions.csv", index=False)
    pd.DataFrame(probes, columns=["fold", "feature", "source", "row", "label", "score"]
                 ).to_csv("aligned_domain_predictions.csv", index=False)


if __name__ == "__main__":
    main()
