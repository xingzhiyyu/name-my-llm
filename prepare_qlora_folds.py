"""Prepare the official competition folds and refit the repository baseline on Fold 0."""
import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold
from threadpoolctl import threadpool_limits

from tune_full_tfidf import centers, cluster_count, shifted


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, default=Path("train.csv"))
    parser.add_argument("--folds", type=Path, help="Existing CSV with id and fold columns")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    train = pd.read_csv(args.train, dtype=str, keep_default_na=False)
    if train.id.duplicated().any() or train.model.nunique() != 18:
        raise ValueError("Expected unique official training IDs and 18 labels")
    if args.folds:
        existing = pd.read_csv(args.folds, dtype={"id": str, "fold": int}).set_index("id")
        if not existing.index.is_unique or set(existing.index) != set(train.id):
            raise ValueError("The existing fold file must cover every training ID once")
        folds = existing.loc[train.id, "fold"].to_numpy()
    else:
        folds = np.empty(len(train), dtype=int)
        splitter = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        for fold, (_, val_indices) in enumerate(splitter.split(train, train.model)):
            folds[val_indices] = fold
    if set(folds) != set(range(5)):
        raise ValueError("Expected five folds numbered 0–4")

    args.out.mkdir(parents=True, exist_ok=True)
    train[["id"]].assign(fold=folds).to_csv(args.out / "folds.csv", index=False)

    config_path = Path("artifacts/full_tfidf_tuning/selected_config.json")
    config = json.loads(config_path.read_text())
    vectorizer = clone(joblib.load("artifacts/linear/word_char_logistic.joblib")["tfidf"])
    fit, val = train[folds != 0], train[folds == 0]
    with threadpool_limits(limits=4):
        fit_vectors = vectorizer.fit_transform(fit.text)
        val_vectors = vectorizer.transform(val.text)
        _, fit_centers = centers(fit_vectors, cluster_count(config["scheme"], len(fit)))
        _, val_centers = centers(val_vectors, cluster_count(config["scheme"], len(val)))
        classifier = LogisticRegression(C=config["C"], max_iter=500, random_state=42)
        classifier.fit(shifted(fit_vectors, fit_centers, config["alpha"], config["unit"]), fit.model)
        pred = classifier.predict(shifted(val_vectors, val_centers, config["alpha"], config["unit"]))

    metrics = {
        "source": "Repository TF-IDF + K-Means centering + logistic regression, refit on Fold 0",
        "val_rows": len(val),
        "accuracy": accuracy_score(val.model, pred),
        "macro_f1": f1_score(val.model, pred, average="macro"),
    }
    val[["id", "model"]].assign(predicted=pred).to_csv(args.out / "baseline_fold0.csv", index=False)
    (args.out / "baseline_fold0.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print(json.dumps(metrics), flush=True)


if __name__ == "__main__":
    main()
