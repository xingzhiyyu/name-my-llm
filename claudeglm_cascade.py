"""Train a Claude/GLM family specialist and evaluate it behind the GLM cascade."""
import json

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import log_loss
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from glm_cascade import ARTIFACTS, MODELS, SPLITS, head_probs, read_frame
from run_glm_drift import classifier, style_features


def family(labels):
    labels = pd.Series(labels, copy=False)
    return np.select([labels.str.startswith("claude-"), labels.isin(MODELS)],
                     ["claude", "glm"], default="other")


def make_candidates():
    text = FeatureUnion([
        ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=3,
                                 max_features=24000, sublinear_tf=True)),
        ("word", TfidfVectorizer(ngram_range=(1, 2), min_df=3,
                                 max_features=16000, sublinear_tf=True)),
    ])
    style = Pipeline([("features", FunctionTransformer(style_features, validate=False)),
                      ("scale", StandardScaler())])
    representations = {
        "style": style,
        "tfidf": text,
        "tfidf_style": FeatureUnion([("text", text), ("style", style)],
                                    transformer_weights={"style": 0.15}),
    }
    for name, transform in representations.items():
        for c in [0.01, 0.1, 1.0]:
            yield name, c, Pipeline([
                ("features", clone(transform)),
                ("model", classifier().set_params(C=c, class_weight="balanced")),
            ])


def train():
    frame = read_frame(SPLITS / "train_split.csv")
    categorical = family(frame.model)
    included = categorical != "other"
    frame = frame[included]
    texts = frame.text.fillna("").to_numpy()
    labels = categorical[included] == "glm"
    fold_splits = list(GroupKFold(5).split(texts, labels, frame.prompt_id))
    results = []
    candidate_models = []
    for feature, c, model in make_candidates():
        oof = np.empty(len(frame))
        for fit, dev in fold_splits:
            model.fit(texts[fit], labels[fit])
            oof[dev] = model.predict_proba(texts[dev])[:, 1]
        losses = 0.5 * (log_loss(labels[labels], oof[labels], labels=[False, True]) +
                        log_loss(labels[~labels], oof[~labels], labels=[False, True]))
        results.append((feature, c, losses, (oof[labels] >= 0.5).mean(),
                        (oof[~labels] < 0.5).mean()))
        candidate_models.append(model)
    metrics = pd.DataFrame(results, columns=["representation", "C", "balanced_log_loss",
                                             "glm_recall", "claude_recall"])
    best = metrics.balanced_log_loss.idxmin()
    model = candidate_models[best].fit(texts, labels)
    out = ARTIFACTS / "claudeglm"
    out.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, out / "family_head.joblib", compress=3)
    metrics.to_csv(out / "training_cv.csv", index=False)
    return model, metrics.loc[best].to_dict(), frame


def reclassify(frame, baseline, probs, specialist, head_path):
    original_family = family(baseline)
    eligible = original_family != "other"
    texts = frame.loc[eligible, "text"].fillna("").tolist()
    p = np.full(len(frame), np.nan)
    p[eligible] = specialist.predict_proba(texts)[:, 1]
    predictions = np.array(baseline, dtype=object)
    to_glm = eligible & (p >= 0.5)
    to_claude = eligible & (p < 0.5)
    claude_cols = probs.columns[probs.columns.str.startswith("claude-")]
    predictions[to_claude] = probs.loc[to_claude, claude_cols].idxmax(axis=1)
    if to_glm.any():
        scores = head_probs(frame.loc[to_glm, "text"].fillna("").tolist(), head_path)
        predictions[to_glm] = np.where(scores >= 0.5, MODELS[1], MODELS[0])
    return predictions, eligible, p


def main():
    specialist, selected, train_frame = train()
    valid = read_frame(SPLITS / "validation_split.csv")
    assert not set(train_frame.prompt_id) & set(valid.prompt_id)
    baseline = pd.read_csv(ARTIFACTS / "validation_predictions.csv", dtype={"id": str})
    baseline = baseline.set_index("id").loc[valid.id]
    with np.load(ARTIFACTS / "validation_blend.npz", allow_pickle=False) as saved:
        probs = pd.DataFrame(saved["probs"], index=saved["ids"], columns=saved["classes"])
    probs = probs.loc[valid.id].set_axis(valid.index)
    actual = valid.model.to_numpy()
    predictions, eligible, p = reclassify(valid, baseline.model.to_numpy(), probs, specialist,
                                          ARTIFACTS / "glm_head.npz")
    before = baseline.model.to_numpy() == actual
    after = predictions == actual
    actual_family = family(actual)
    old_family, new_family = family(baseline.model), family(predictions)
    output = ARTIFACTS / "claudeglm"
    rows = valid[["id", "prompt_id"]].assign(actual=actual, original=baseline.blend.to_numpy(),
        cascade=baseline.model.to_numpy(), specialist=predictions, routed_to_specialist=eligible,
        p_glm=p)
    rows.to_csv(output / "validation_predictions.csv", index=False)
    mapping = {}
    for name, prediction in [("original", rows.original), ("cascade", rows.cascade),
                             ("specialist", rows.specialist)]:
        matrix = pd.crosstab(valid.model, prediction).reindex(
            index=sorted(valid.model.unique()), columns=sorted(valid.model.unique()), fill_value=0)
        matrix.to_csv(output / f"confusion_{name}.csv")
        mapping[name] = {"correct": int((prediction == actual).sum()),
                         "claude_correct": int(((prediction == actual) & (actual_family == "claude")).sum()),
                         "glm_correct": int(((prediction == actual) & (actual_family == "glm")).sum()),
                         "claude_as_glm": int(((actual_family == "claude") & (family(prediction) == "glm")).sum()),
                         "glm_as_claude": int(((actual_family == "glm") & (family(prediction) == "claude")).sum())}
    details = {"selected": selected, "training_rows": len(train_frame),
               "routed": int(eligible.sum()), "wrong_to_right": int((~before & after).sum()),
               "right_to_wrong": int((before & ~after).sum()),
               "claude_to_glm": int(((old_family == "claude") & (new_family == "glm")).sum()),
               "glm_to_claude": int(((old_family == "glm") & (new_family == "claude")).sum()),
               "variants": mapping}
    (output / "metrics.json").write_text(json.dumps(details, indent=2) + "\n")
    print(json.dumps(details, indent=2))


if __name__ == "__main__":
    main()
