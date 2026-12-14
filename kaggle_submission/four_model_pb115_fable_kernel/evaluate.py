"""Compare fixed PB115 weights on existing S6500 holdout predictions."""
import argparse
import ast
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.preprocessing import StandardScaler, normalize


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("features", type=Path)
    args = parser.parse_args()
    source = Path("kaggle_submission/four_model_qwen9250_llama6500_t1v2_kernel/infer.py")
    tree = ast.parse(source.read_text())
    names = {"softmax", "sinkhorn", "build_tfidf", "build_sparse_sim_graph",
             "compute_adaptive_alpha", "center_with_graph_self_included", "fuse_four_models"}
    body = [node for node in tree.body if
            (isinstance(node, ast.FunctionDef) and node.name in names) or
            (isinstance(node, ast.Assign) and isinstance(node.value, ast.Constant)
             and all(isinstance(target, ast.Name) for target in node.targets))]
    scope = dict(json=json, np=np, sparse=sparse, CountVectorizer=CountVectorizer, normalize=normalize)
    exec(compile(ast.Module(body=body, type_ignores=[]), str(source), "exec"), scope)
    train = pd.read_csv("artifacts/mlp/train_split.csv", dtype=str).set_index("id")
    valid = pd.read_csv("artifacts/mlp/validation_split.csv", dtype=str).set_index("id")
    assert not set(train.prompt_id) & set(valid.prompt_id)
    dataset = Path("kaggle_submission/pool120k_dataset")
    vocab = json.loads((dataset / "vocab.json").read_text())
    with np.load(dataset / "portable_model.npz") as weights:
        classes = weights["classes"].tolist()
        x = scope["build_tfidf"](valid.text.tolist(), vocab["char_vocab"], vocab["word_vocab"],
                                 weights["char_idf"], weights["word_idf"])
        linear = x @ weights["coef"].T + weights["intercept"]
    run = Path("artifacts/deberta_gpuhome/pool120k_results/extra_epoch")
    deb_ids = pd.Index(pd.read_csv(run / "best_acc_predictions.csv", dtype=str).id)
    config = json.loads(Path("kaggle_submission/deberta_pool120k_dataset/config.json").read_text())
    deb_classes = [config["id2label"][str(i)] for i in range(len(classes))]
    def align(z, ids, labels):
        rows, cols = pd.Index(ids).get_indexer(valid.index), pd.Index(labels).get_indexer(classes)
        assert min(rows) >= 0 and min(cols) >= 0
        return z[np.ix_(rows, cols)]
    deb = align(np.load(run / "best_acc_logits.npy"), deb_ids, deb_classes)
    with np.load("artifacts/four_model_eval/output/val_logits_qwen9250_llama6500.npz") as data:
        qwen = align(data["qwen9250"], data["ids"], data["classes"])
        llama = align(data["llama6500"], data["ids"], data["classes"])
    base, _ = scope["fuse_four_models"](linear, deb, qwen, llama, x)
    spec = json.loads((args.features / "spec.json").read_text())
    frame = pd.concat([pd.read_csv(args.features / f"{tag}_features.csv", dtype={"id": str})
                       .set_index("id").add_prefix(f"{tag}:") for tag in ("flash", "glm53")], axis=1)
    for key in spec["diff_features"]:
        frame[f"d:{key}"] = frame[f"flash:{key}"] - frame[f"glm53:{key}"]
    frame = frame[spec["features_54"]].join(
        pd.read_parquet(args.features / "paired_token_features.parquet")[spec["features_61"]])
    scaler = StandardScaler().fit(frame.loc[train.index])
    head = LogisticRegression(C=0.025, max_iter=1000).fit(scaler.transform(frame.loc[train.index]), train.model)
    evidence = head.predict_proba(scaler.transform(frame.loc[valid.index]))[:, [list(head.classes_).index(c) for c in classes]]
    glm = [classes.index(c) for c in ("glm-5.3", "glm-5.3-flash")]
    other = [i for i in range(len(classes)) if i not in glm]
    keep = np.argsort(-base[:, glm].sum(axis=1), kind="stable")[:int(0.4 * len(base))]
    folds = pd.read_csv("artifacts/qlora_data/folds.csv", dtype={"id": str}).set_index("id")
    clean = folds.loc[valid.index].fold.to_numpy() != 0
    fable = classes.index("claude-fable-5")
    adjustment = np.zeros_like(base)
    adjustment[np.ix_(keep, glm)] = .30 * (
        np.log(evidence[np.ix_(keep, glm)]) -
        np.log(evidence[np.ix_(keep, other)].mean(axis=1, keepdims=True)))
    scores = np.log(base) + adjustment
    candidates = np.zeros(len(base), dtype=bool)
    candidates[keep] = True
    top_two = np.argsort(-scores, axis=1, kind="stable")[:, :2]
    tied = candidates & (top_two[:, 1] == fable) & np.isin(top_two[:, 0], glm)
    fable_odds = np.log(evidence[:, fable] / evidence[:, glm].max(axis=1))
    for weight in (0, .15, .30, .50, 1.0):
        adjusted = scores.copy()
        adjusted[tied, fable] += weight * np.clip(fable_odds[tied], 0, 2)
        pred = np.asarray(classes)[adjusted.argmax(1)]
        mask = valid.model == classes[fable]
        print(weight, "BA540", round(balanced_accuracy_score(valid.model, pred), 4),
              "BA436", round(balanced_accuracy_score(valid.model[clean], pred[clean]), 4),
              "Fable TP/FP", int(sum((pred == classes[fable]) & mask)),
              int(sum((pred == classes[fable]) & ~mask)),
              "GLM correct", sum((pred == valid.model) & valid.model.isin(np.asarray(classes)[glm])))


if __name__ == "__main__":
    main()
