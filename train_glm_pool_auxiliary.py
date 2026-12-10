"""Add Claude as a background class to the existing Open Pool logistic heads."""
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline


def main():
    root = Path.cwd()
    out = root / "pool_logistic"
    src = pd.read_csv(root / "external.csv")
    source = src.loc[src.source.eq("open_pool"), ["text", "model"]]
    claude = pd.read_csv(root / "claude_auxiliary.csv")
    assert claude.model.str.startswith("claude-").all()
    train = pd.concat([source, claude.assign(model="claude")], ignore_index=True)
    target = train.model.to_numpy()
    mass = train.model.value_counts().to_dict()
    weights = np.array([len(source) * (.25 if label == "claude" else .5) / mass[label]
                        for label in target])
    valid = pd.read_csv(root / "validation_split.csv", dtype={"id": str})
    scores = valid[["id", "prompt_id", "model"]].copy()
    for name, c in [("style", .01), ("tfidf", 1.), ("tfidf_style", 1.)]:
        original = joblib.load(out / f"{name}.joblib")
        features = original.named_steps["features"]
        matrix = features.transform(train.text.fillna("").to_numpy())
        head = LogisticRegression(C=c, solver="lbfgs", max_iter=500)
        head.fit(matrix, target, sample_weight=weights)
        model = Pipeline([("features", features), ("classifier", head)])
        probs = model.predict_proba(valid.text.fillna("").to_numpy())
        cols = list(head.classes_)
        p_glm = probs[:, [cols.index("glm-5.3"), cols.index("glm-5.3-flash")]].sum(axis=1)
        scores[name] = probs[:, cols.index("glm-5.3-flash")] / np.maximum(p_glm, 1e-12)
        scores[f"claude_{name}"] = probs[:, cols.index("claude")]
        scores[f"family_{name}"] = np.where(head.classes_[probs.argmax(axis=1)] == "claude",
                                            "claude", "glm")
        joblib.dump(model, out / f"{name}_claude.joblib", compress=3)
        scores.to_csv(out / "scores_with_claude.csv", index=False)
        print(f"completed {name} with Claude, iterations={head.n_iter_.max()}", flush=True)


if __name__ == "__main__":
    main()
