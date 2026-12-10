"""Train and run a specialist behind the existing TF-IDF + DeBERTa blend."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.metrics import accuracy_score, f1_score, log_loss, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

from kaggle_submission.deberta120k_linear_blend_kernel.infer import predict_blend
from run_glm_drift import MODELS, classifier, style_features

ROOT = Path(__file__).resolve().parent
ARTIFACTS = ROOT / "artifacts/glm_cascade"
SPLITS = ROOT / "artifacts/mlp"
LINEAR = ROOT / "kaggle_submission/pool120k_dataset"
DEBERTA = ROOT / "kaggle_submission/deberta_pool120k_dataset"
FAMILY = "glm"
C_GRID = [0.001, 0.01, 0.1, 1.0, 10.0]


def read_frame(path):
    frame = pd.read_csv(path, dtype={"id": str})
    if not frame.id.is_unique:
        raise ValueError(f"Input contains duplicate ids: {path}")
    return frame


def glm_only(frame):
    return frame[frame.model.isin(MODELS)].copy()


def train_head(train_path, output):
    frame = glm_only(read_frame(train_path))
    x = style_features(frame.text.fillna("").tolist())
    y = (frame.model == MODELS[1]).astype(int).to_numpy()
    losses = np.zeros(len(C_GRID))
    for fit, dev in GroupKFold(n_splits=5).split(x, y, groups=frame.prompt_id):
        scale = StandardScaler().fit(x[fit])
        train_x = scale.transform(x[fit]).clip(-8, 8)
        dev_x = scale.transform(x[dev]).clip(-8, 8)
        for i, c in enumerate(C_GRID):
            head = classifier().set_params(C=c).fit(train_x, y[fit])
            losses[i] += len(dev) * log_loss(y[dev], head.predict_proba(dev_x), labels=[0, 1])
    scale = StandardScaler().fit(x)
    c = C_GRID[int(losses.argmin())]
    head = classifier().set_params(C=c).fit(scale.transform(x).clip(-8, 8), y)
    output.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output / "glm_head.npz", classes=MODELS, mean=scale.mean_,
                        scale=scale.scale_, coef=head.coef_[0], intercept=head.intercept_[0])
    metadata = {"train_rows": len(frame), "train_prompts": frame.prompt_id.nunique(),
                "selected_C": c, "cv_log_loss": dict(zip(map(str, C_GRID), losses / len(frame)))}
    (output / "head_training.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(json.dumps(metadata))


def head_probs(texts, weights):
    if not len(texts):
        return np.empty(0)
    with np.load(weights, allow_pickle=False) as saved:
        if saved["classes"].tolist() != MODELS:
            raise ValueError("GLM specialist class order mismatch")
        x = ((style_features(texts) - saved["mean"]) / saved["scale"]).clip(-8, 8)
        return expit(x @ saved["coef"] + saved["intercept"])


def route(classes, probs):
    classes = list(classes)
    if len(classes) != len(set(classes)) or probs.shape[1] != len(classes):
        raise ValueError("Invalid blend class table")
    glm = [classes.index(model) for model in MODELS]
    rest = [i for i in range(len(classes)) if i not in glm]
    remaining = np.asarray([classes[i] for i in rest] + [FAMILY])
    merged = np.column_stack([probs[:, rest], probs[:, glm].sum(axis=1)])
    family = remaining[merged.argmax(axis=1)]
    original = np.asarray(classes)[probs.argmax(axis=1)]
    conditional = np.asarray(MODELS)[probs[:, glm].argmax(axis=1)]
    return family, original, conditional, merged[:, -1]


def cascade(frame, classes, probs, head_path, score_all=False):
    family, original, conditional, family_prob = route(classes, probs)
    routed = family == FAMILY
    score_mask = routed | frame.model.isin(MODELS).to_numpy() if score_all else routed
    p_flash = np.full(len(frame), np.nan)
    p_flash[score_mask] = head_probs(frame.loc[score_mask, "text"].fillna("").tolist(), head_path)
    model = family.copy()
    model[routed] = np.where(p_flash[routed] >= 0.5, MODELS[1], MODELS[0])
    same_router = family.copy()
    same_router[routed] = conditional[routed]
    return pd.DataFrame({"id": frame.id, "model": model, "route": family, "blend": original,
                         "blend_with_merged_route": same_router, "p_glm": family_prob,
                         "p_flash_given_glm": p_flash})


def blend(frame):
    return predict_blend(frame.text.fillna("").tolist(), LINEAR / "vocab.json",
                         LINEAR / "portable_model.npz", DEBERTA)


def evaluate(train_path, valid_path, artifact_dir, cached):
    train = read_frame(train_path)
    valid = read_frame(valid_path)
    if set(train.prompt_id) & set(valid.prompt_id) or set(train.id) & set(valid.id):
        raise ValueError("Official training and validation splits overlap")
    if cached is None:
        classes, probs = blend(valid)
    else:
        with np.load(cached, allow_pickle=False) as saved:
            if not np.array_equal(saved["ids"], valid.id.to_numpy(dtype=str)):
                raise ValueError("Cached blend row IDs do not match validation")
            classes, probs = saved["classes"], saved["probs"]
    result = cascade(valid, classes, probs, artifact_dir / "glm_head.npz", score_all=True)
    y = valid.model.to_numpy()
    actual_glm = np.isin(y, MODELS)
    true_family = np.where(actual_glm, FAMILY, y)
    routed = result.route.eq(FAMILY).to_numpy()
    called = actual_glm & routed
    y_binary = y[actual_glm] == MODELS[1]
    p_flash = result.loc[actual_glm, "p_flash_given_glm"]

    metrics = {
        "rows": len(valid),
        "glm_rows": int(actual_glm.sum()),
        "route": {"accuracy": accuracy_score(true_family, result.route),
                  "glm_true_positive": int(called.sum()),
                  "glm_false_positive": int((routed & ~actual_glm).sum()),
                  "glm_routed": int(routed.sum())},
        "head_given_true_glm": {"accuracy": accuracy_score(y_binary, p_flash >= 0.5),
                               "auc": roc_auc_score(y_binary, p_flash),
                               "correct_if_routed": int((result.model[called] == y[called]).sum())},
        "variants": {},
    }
    for variant in ["blend", "blend_with_merged_route", "model"]:
        pred = result[variant]
        metrics["variants"][variant] = {
            "accuracy": accuracy_score(y, pred),
            "macro_f1": f1_score(y, pred, average="macro"),
            "glm_end_to_end_accuracy": accuracy_score(y[actual_glm], pred[actual_glm]),
            "correct": int((y == pred).sum()),
        }
    result.assign(actual=y, prompt_id=valid.prompt_id).to_csv(
        artifact_dir / "validation_predictions.csv", index=False)
    (artifact_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print(json.dumps(metrics, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact-dir", type=Path, default=ARTIFACTS)
    sub = parser.add_subparsers(dest="command", required=True)
    t = sub.add_parser("train")
    t.add_argument("--train", type=Path, default=SPLITS / "train_split.csv")
    v = sub.add_parser("evaluate")
    v.add_argument("--train", type=Path, default=SPLITS / "train_split.csv")
    v.add_argument("--validation", type=Path, default=SPLITS / "validation_split.csv")
    v.add_argument("--cached-blend", type=Path)
    i = sub.add_parser("predict")
    i.add_argument("input", type=Path)
    i.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.command == "train":
        train_head(args.train, args.artifact_dir)
    elif args.command == "evaluate":
        evaluate(args.train, args.validation, args.artifact_dir, args.cached_blend)
    else:
        frame = read_frame(args.input)
        classes, probs = blend(frame)
        result = cascade(frame, classes, probs, args.artifact_dir / "glm_head.npz")
        args.output.parent.mkdir(parents=True, exist_ok=True)
        result[["id", "model"]].to_parquet(args.output, index=False)
        print(f"Wrote {len(result)} predictions to {args.output}")


if __name__ == "__main__":
    main()
