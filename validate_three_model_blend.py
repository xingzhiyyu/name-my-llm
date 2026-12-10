"""Evaluate adding Qwen3 QLoRA OOF evidence to the existing Kaggle blend."""
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import softmax as scipy_softmax
from sklearn.metrics import f1_score
from sklearn.model_selection import GroupKFold

OUT = Path("artifacts/three_model_blend")


def softmax(scores):
    return scipy_softmax(scores, axis=1)


def blend(base, qwen_logits, weight, temperature, threshold, kimi_index=None, kimi_weight=0.0):
    """Add Qwen evidence in log probability space on ambiguous base predictions."""
    margin = np.diff(np.sort(base, axis=1)[:, -2:], axis=1)
    applied = weight * (margin < threshold)
    p = softmax((1 - applied) * np.log(np.clip(base, 1e-12, 1))
                + applied * qwen_logits / temperature)
    if not kimi_weight:
        return p
    qwen = softmax(qwen_logits / temperature)
    scores = np.log(np.clip(p, 1e-12, 1))
    scores[:, kimi_index] += kimi_weight * (
        np.log(np.clip(qwen[:, kimi_index], 1e-12, 1)) - scores[:, kimi_index]
    )
    return softmax(scores)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    labels = pd.read_csv("artifacts/mlp/validation_split.csv", dtype=str).set_index("id")
    qwen = pd.read_csv("artifacts/qlora/oof.csv", dtype={"id": str}).set_index("id", verify_integrity=True)
    with np.load("artifacts/glm_cascade/validation_blend.npz") as cached:
        ids, classes, base = (cached[key] for key in ("ids", "classes", "probs"))
    labels = labels.loc[ids]
    qwen = qwen.loc[ids]
    if not qwen.model.equals(labels.model):
        raise ValueError("Qwen OOF rows do not match the historical validation labels")
    logits = qwen[[f"logit_{name}" for name in classes]].to_numpy()
    actual = pd.Categorical(labels.model, categories=classes).codes
    rows = np.arange(len(actual))
    kimi_index = list(classes).index("kimi-k3")

    # The anchor is included as a candidate. Restrict Qwen to a minority of evidence.
    configs = [(0.0, 1.0, 1.0)] + list(itertools.product(
        (0.05, 0.10, 0.15, 0.20, 0.25), (1.0, 1.5, 2.0), (0.10, 0.20, 0.35, 1.0)
    ))
    predictions = np.stack([blend(base, logits, *config) for config in configs])
    losses = -np.log(np.clip(predictions[:, rows, actual], 1e-12, 1))
    cross_fit = np.empty_like(base)
    cross_fit_kimi = np.empty_like(base)
    kimi_weights = (0.0, 0.15, 0.25, 0.35, 0.50)
    kimi_predictions = np.stack([
        [blend(base, logits, *config, kimi_index=kimi_index, kimi_weight=w) for w in kimi_weights]
        for config in configs
    ])
    kimi_losses = -np.log(np.clip(kimi_predictions[:, :, rows, actual], 1e-12, 1))
    selection = []
    kimi_selection = []
    for fit, test in GroupKFold(5).split(rows, groups=labels.prompt_id):
        chosen = int(losses[:, fit].mean(axis=1).argmin())
        cross_fit[test] = predictions[chosen, test]
        selection.append(configs[chosen])
        chosen_kimi = int(kimi_losses[chosen][:, fit].mean(axis=1).argmin())
        cross_fit_kimi[test] = kimi_predictions[chosen, chosen_kimi, test]
        kimi_selection.append(kimi_weights[chosen_kimi])
    selected = int(losses.mean(axis=1).argmin())

    def metrics(p):
        pred = p.argmax(axis=1)
        return {"accuracy": float((pred == actual).mean()),
                "correct": int((pred == actual).sum()),
                "macro_f1": f1_score(actual, pred, average="macro"),
                "log_loss": float(-np.log(np.clip(p[rows, actual], 1e-12, 1)).mean())}

    base_correct = base.argmax(axis=1) == actual
    new_correct = cross_fit_kimi.argmax(axis=1) == actual
    delta = new_correct.astype(int) - base_correct.astype(int)
    group_delta = pd.DataFrame({"group": labels.prompt_id.to_numpy(), "delta": delta}).groupby("group").delta.agg(["sum", "size"])
    boot = np.random.default_rng(42).integers(len(group_delta), size=(10000, len(group_delta)))
    ci = np.quantile(group_delta["sum"].to_numpy()[boot].sum(axis=1)
                     / group_delta["size"].to_numpy()[boot].sum(axis=1), [0.025, 0.975])

    weight, temperature, threshold = configs[selected]
    selected_kimi = int(kimi_losses[selected].mean(axis=1).argmin())

    def kimi_metrics(p):
        pred = p.argmax(axis=1) == kimi_index
        truth = actual == kimi_index
        return {"true_positive": int((truth & pred).sum()), "false_positive": int((~truth & pred).sum()),
                "support": int(truth.sum())}

    result = {"rows": len(rows), "prompt_groups": labels.prompt_id.nunique(), "base": metrics(base),
              "cross_fit": metrics(cross_fit), "cross_fit_with_kimi": metrics(cross_fit_kimi),
              "selected_on_all": metrics(kimi_predictions[selected, selected_kimi]),
              "kimi": {"base": kimi_metrics(base), "qwen": kimi_metrics(softmax(logits)),
                       "cross_fit": kimi_metrics(cross_fit), "cross_fit_with_kimi": kimi_metrics(cross_fit_kimi),
                       "selected_on_all": kimi_metrics(kimi_predictions[selected, selected_kimi])},
              "deployment": {"weight": weight, "temperature": temperature, "threshold": threshold,
                             "kimi_weight": kimi_weights[selected_kimi]},
              "kimi_fold_choices": kimi_selection,
              "fold_choices": selection, "fixed_to_wrong": int((delta == -1).sum()),
              "wrong_to_fixed": int((delta == 1).sum()), "paired_group_bootstrap_ci": ci.tolist()}
    (OUT / "metrics.json").write_text(json.dumps(result, indent=2) + "\n")
    labels[["model", "prompt_id"]].assign(baseline=classes[base.argmax(axis=1)],
        cross_fit=classes[cross_fit.argmax(axis=1)],
        cross_fit_with_kimi=classes[cross_fit_kimi.argmax(axis=1)]).to_csv(OUT / "validation_predictions.csv")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
