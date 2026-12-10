"""Compare fixed and prompt-cross-fitted Claude-family/GLM decisions."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from claudeglm_cascade import family
from glm_cascade import ARTIFACTS, MODELS, SPLITS, head_probs, read_frame

OUT = ARTIFACTS / "claudeglm_v2"


def main(output=OUT):
    frame = read_frame(SPLITS / "validation_split.csv")
    baseline = pd.read_csv(ARTIFACTS / "validation_predictions.csv", dtype={"id": str})
    old_v1 = pd.read_csv(ARTIFACTS / "claudeglm/validation_predictions.csv", dtype={"id": str})
    baseline = baseline.set_index("id").loc[frame.id].set_axis(frame.index)
    old_v1 = old_v1.set_index("id").loc[frame.id].set_axis(frame.index)
    with np.load(ARTIFACTS / "validation_blend.npz", allow_pickle=False) as saved:
        probabilities = pd.DataFrame(saved["probs"], index=saved["ids"], columns=saved["classes"])
    probabilities = probabilities.loc[frame.id].set_axis(frame.index)
    claude = probabilities.loc[:, probabilities.columns.str.startswith("claude-")]
    glm = probabilities[MODELS]
    cm, gm = claude.max(axis=1), glm.max(axis=1)
    cs, gs = claude.sum(axis=1), glm.sum(axis=1)
    c2 = np.sort(claude.to_numpy(), axis=1)[:, -2:].sum(axis=1)
    duo = claude["claude-fable-5"] + claude["claude-opus-5"]
    true_family = family(frame.model)
    eligible = family(baseline.model) != "other"
    base_glm = family(baseline.model) == "glm"
    head = head_probs(frame.loc[eligible, "text"].tolist(), ARTIFACTS / "glm_head.npz")
    labels = frame.model.to_numpy()
    glm_pick = baseline.model.to_numpy(copy=True)
    glm_pick[eligible] = np.where(head >= 0.5, MODELS[1], MODELS[0])
    claude_pick = claude.idxmax(axis=1).to_numpy()
    non_glm = probabilities.drop(columns=MODELS).idxmax(axis=1).to_numpy()

    def log_ratio(x, y):
        return np.log(np.maximum(x, 1e-12)) - np.log(np.maximum(y, 1e-12))

    features = np.column_stack([
        log_ratio(gs, cm), log_ratio(gs, cs), log_ratio(gs, c2),
        log_ratio(gs, duo), log_ratio(gm, cm), glm.min(axis=1) / gs,
        baseline.p_glm, old_v1.p_glm.fillna(0.5),
    ])
    fixed = {"existing_cascade": base_glm, "specialist_v1": old_v1.p_glm.to_numpy() >= 0.5,
             "family_probability_sum": gs.to_numpy() >= cs.to_numpy(),
             "family_mass_equal_prior": gs.to_numpy() / len(MODELS) >= cs.to_numpy() / len(claude.columns),
             "claude_top2": gs.to_numpy() >= c2}
    out = frame[["id", "prompt_id", "model"]].rename(columns={"model": "actual"})
    out["eligible"] = eligible
    improvements = []

    def finish(name, decision, fallback=claude_pick):
        predictions = baseline.model.to_numpy(copy=True)
        predictions[eligible] = np.where(decision[eligible], glm_pick[eligible], fallback[eligible])
        predicted_family = family(predictions)
        hit = predictions == labels
        original_hit = baseline.model.to_numpy() == labels
        row = {
            "variant": name, "correct": int(hit.sum()),
            "wrong_to_right": int((hit & ~original_hit).sum()),
            "right_to_wrong": int((~hit & original_hit).sum()),
            "family_correct_on_routed_true_claude_glm": int(
                (eligible & (true_family != "other") & (predicted_family == true_family)).sum()),
            "glm_family_recall_n": int(((true_family == "glm") & (predicted_family == "glm")).sum()),
            "claude_as_glm": int(((true_family == "claude") & (predicted_family == "glm")).sum()),
            "glm_as_claude": int(((true_family == "glm") & (predicted_family == "claude")).sum()),
        }
        out[name] = predictions
        improvements.append(row)

    for name, decision in fixed.items():
        finish(name, decision)
    finish("fable_opus_veto", base_glm & (gs.to_numpy() > duo.to_numpy()), fallback=non_glm)
    finish("claude_top2_veto", base_glm & (gs.to_numpy() >= c2), fallback=non_glm)
    finish("all_claude_veto", base_glm & (gs.to_numpy() >= cs.to_numpy()), fallback=non_glm)
    sources = {"blend_calibrated": features}
    pool_path = OUT / "pool_scores.csv"
    if pool_path.exists():
        text = pd.read_csv(pool_path, dtype={"id": str}).set_index("id").loc[frame.id]
        for name in ["official", "equal", "pool_heavy"]:
            finish(f"text_{name}", text[name].to_numpy() >= 0)
        sources["blend_and_pool_calibrated"] = np.column_stack([features, text.to_numpy()])

    neural_path = output / "neural_scores.csv"
    if neural_path.exists():
        neural = pd.read_csv(neural_path, dtype={"id": str}).set_index("id").loc[frame.id]
        for name in neural.columns:
            z = neural[name].to_numpy()
            finish(f"neural_{name}", z >= 0)
            finish(f"neural_{name}_veto", base_glm & (z >= 0), fallback=non_glm)
        sources["blend_and_neural_calibrated"] = np.column_stack([features, neural.to_numpy()])

    group = frame.prompt_id.to_numpy()
    r = np.flatnonzero(eligible)
    c_values = [0.01, 0.1, 1]
    choices = []

    # Learn only a conservative veto. Keep the original Claude and other-family routes.
    # Every cutoff applies to a held-out prompt group.
    veto_features = {"all_claude_top2_margin": log_ratio(c2, gs)}
    if pool_path.exists():
        text_vote = (text["equal"].to_numpy() + text["pool_heavy"].to_numpy()) / 2
        veto_features["top2_and_text_margin"] = log_ratio(c2, gs) - 0.25 * text_vote
    for feature, margin in veto_features.items():
        for recall_floor in [0.8, 0.9]:
            accepted = base_glm.copy()
            for fold, (a, b) in enumerate(GroupKFold(5).split(r, groups=group[r])):
                fit, test = r[a], r[b]
                fit, test = fit[base_glm[fit]], test[base_glm[test]]
                best = None
                for cut in [0, .05, .10, .15, .20, .30, .45, np.inf]:
                    keep = margin[fit] <= cut
                    truth = true_family[fit] == "glm"
                    if (keep & truth).sum() < recall_floor * truth.sum():
                        continue
                    predicted = np.where(keep, glm_pick[fit], non_glm[fit])
                    candidate = (-(predicted == labels[fit]).sum(), -(keep & truth).sum(), -cut)
                    if best is None or candidate < best:
                        best = candidate
                cutoff = -best[-1]
                accepted[test] = margin[test] <= cutoff
                choices.append((feature, f"veto_{recall_floor}", fold, np.nan, cutoff))
            finish(f"{feature}_veto_{recall_floor}", accepted, fallback=non_glm)

    for name, x in sources.items():
        for goal in ["family", "exact_with_recall"]:
            decision = np.zeros(len(frame), dtype=bool)
            for fold, (a, b) in enumerate(GroupKFold(5).split(r, groups=group[r])):
                train, test = r[a], r[b]

                def model(fit, c):
                    fit = fit[true_family[fit] != "other"]
                    return make_pipeline(StandardScaler(), LogisticRegression(C=c, solver="liblinear")
                    ).fit(x[fit], true_family[fit] == "glm")

                best = None
                for c in c_values:
                    score = np.empty(len(train))
                    for itrain, idev in GroupKFold(4).split(train, groups=group[train]):
                        score[idev] = model(train[itrain], c).decision_function(x[train[idev]])
                    for offset in [-0.8, -0.4, 0, 0.4, 0.8]:
                        prediction = score >= offset
                        if goal == "family":
                            correct = ((prediction & (true_family[train] == "glm")) |
                                       (~prediction & (true_family[train] == "claude"))).sum()
                        else:
                            true_glm = true_family[train] == "glm"
                            if (prediction & true_glm).sum() < 0.9 * (base_glm[train] & true_glm).sum():
                                continue
                            final = np.where(prediction, glm_pick[train], claude_pick[train])
                            correct = (final == labels[train]).sum()
                        choice = (-correct, abs(offset), c, offset)
                        if best is None or choice < best:
                            best = choice
                if best is None:
                    decision[test] = base_glm[test]
                    choices.append((name, goal, fold, np.nan, np.nan))
                else:
                    _, _, c, offset = best
                    decision[test] = model(train, c).decision_function(x[test]) >= offset
                    choices.append((name, goal, fold, c, offset))
            finish(f"{name}_{goal}", decision)
    output.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(choices, columns=["model", "goal", "fold", "C", "offset"]).to_csv(
        output / "calibration_folds.csv", index=False)
    pd.DataFrame(improvements).to_csv(output / "metrics.csv", index=False)
    out.to_csv(output / "validation_predictions.csv", index=False)
    print(json.dumps(improvements, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT)
    main(parser.parse_args().output)
