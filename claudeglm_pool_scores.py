"""Learn independent Claude-vs-GLM text scores from official train and Open Pool."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from run_glm_drift import MODELS, key, style_features


def main():
    root = Path.cwd()
    train = pd.read_csv(root / "train_split.csv", dtype={"id": str})
    valid = pd.read_csv(root / "validation_split.csv", dtype={"id": str})
    assert not set(train.prompt_id) & set(valid.prompt_id)
    target = train.model.isin(MODELS) | train.model.str.startswith("claude-")
    official = train[target].copy()
    models = set(official.model)
    pool = pd.read_parquet(root.parent / "data/ntl_open_pool.parquet",
                           columns=["model", "prompt_canon", "text"])
    pool = pool[pool.model.isin(models)].dropna().drop_duplicates("text").copy()
    official_keys = set(pd.concat([train, valid]).text.map(key))
    pool = pool[~pool.text.map(key).isin(official_keys)]
    pool = pool.sample(frac=1, random_state=53).drop_duplicates(["prompt_canon", "model"])
    pool = pool.groupby("model", group_keys=False).head(1500)
    data = pd.concat([official, pool], ignore_index=True)
    labels = data.model.isin(MODELS).to_numpy()
    x, test_x = [], []
    for analyzer, ngrams in [("char_wb", (2, 5)), ("word", (1, 2))]:
        vectorizer = TfidfVectorizer(analyzer=analyzer, ngram_range=ngrams, min_df=3,
                                     max_features=30000, sublinear_tf=True, dtype=np.float32)
        x.append(vectorizer.fit_transform(data.text))
        test_x.append(vectorizer.transform(valid.text))
    style = style_features(data.text.tolist())
    style_test = style_features(valid.text.tolist())
    scaler = StandardScaler().fit(style[:len(official)])
    x.append(sparse.csr_matrix(scaler.transform(style).clip(-8, 8) * .15))
    test_x.append(sparse.csr_matrix(scaler.transform(style_test).clip(-8, 8) * .15))
    x, test_x = sparse.hstack(x, format="csr"), sparse.hstack(test_x, format="csr")
    scores = {"id": valid.id}
    for name, share in [("official", 0.0), ("equal", 0.5), ("pool_heavy", 0.8)]:
        weight = np.zeros(len(data))
        for start, stop, domain_weight in [(0, len(official), 1-share),
                                           (len(official), len(data), share)]:
            for label in [False, True]:
                idx = np.flatnonzero(labels[start:stop] == label) + start
                weight[idx] = len(official) * domain_weight / (2 * len(idx))
        used = np.flatnonzero(weight)
        model = LogisticRegression(C=1, solver="liblinear").fit(
            x[used], labels[used], sample_weight=weight[used])
        scores[name] = model.decision_function(test_x)
        print(f"completed {name}", flush=True)
    pd.DataFrame(scores).to_csv(root / "pool_scores.csv", index=False)
    (root / "pool_receipt.json").write_text(json.dumps(pool.model.value_counts().to_dict(), indent=2))


if __name__ == "__main__":
    main()
