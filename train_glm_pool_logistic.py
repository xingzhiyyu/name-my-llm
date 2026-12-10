"""Fit three GLM binary logistic models using only deduplicated Open Pool."""
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from run_glm_drift import style_features


def main():
    root = Path.cwd()
    out = root / "pool_logistic"
    out.mkdir(exist_ok=True)
    source = pd.read_csv(root / "external.csv")
    source = source[source.source.eq("open_pool")]
    valid = pd.read_csv(root / "validation_split.csv", dtype={"id": str})
    x = source.text.fillna("").to_numpy()
    test = valid.text.fillna("").to_numpy()
    y = source.model.eq("glm-5.3-flash").to_numpy()
    print(f"Open Pool train rows: {len(x)}; label counts: {source.model.value_counts().to_dict()}",
          flush=True)

    style = Pipeline([("extract", FunctionTransformer(style_features, validate=False)),
                      ("scale", StandardScaler())])
    style_train = style.fit_transform(x)
    style_test = style.transform(test)
    tfidf = FeatureUnion([
        ("character", TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5),
                                      max_features=40000, min_df=3, sublinear_tf=True,
                                      dtype=np.float32)),
        ("word", TfidfVectorizer(ngram_range=(1, 2), max_features=30000,
                                 min_df=3, sublinear_tf=True, dtype=np.float32)),
    ])
    text_train = tfidf.fit_transform(x)
    text_test = tfidf.transform(test)
    print(f"TF-IDF shape {text_train.shape}, nonzero entries {text_train.nnz:,}", flush=True)
    combined = FeatureUnion([("text", tfidf), ("style", style)],
                            transformer_weights={"style": .2})
    arms = [
        ("style", .01, style, style_train, style_test),
        ("tfidf", 1., tfidf, text_train, text_test),
        ("tfidf_style", 1., combined,
         sparse.hstack([text_train, sparse.csr_matrix(style_train * .2)], format="csr"),
         sparse.hstack([text_test, sparse.csr_matrix(style_test * .2)], format="csr")),
    ]
    scores = valid[["id", "prompt_id", "model"]].copy()
    for name, c, features, fit, score in arms:
        head = LogisticRegression(C=c, class_weight="balanced", solver="liblinear", max_iter=1000)
        head.fit(fit, y)
        model = Pipeline([("features", features), ("classifier", head)])
        scores[name] = head.predict_proba(score)[:, 1]
        np.testing.assert_allclose(model.predict_proba(test[:5])[:, 1], scores[name].iloc[:5],
                                   rtol=1e-5, atol=1e-8)
        joblib.dump(model, out / f"{name}.joblib", compress=3)
        scores.to_csv(out / "scores.csv", index=False)
        print(f"completed {name}, C={c:g}, iterations={head.n_iter_.max()}", flush=True)


if __name__ == "__main__":
    main()
