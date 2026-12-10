"""Build a standalone Kaggle kernel for the Fable/Opus-weighted GLM cascade."""
import ast
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "kaggle_submission/deberta120k_linear_blend_kernel"
OUTPUT = ROOT / "kaggle_submission/deberta120k_glm_veto_kernel"


def source_of(path, name):
    source = path.read_text()
    node = next(node for node in ast.parse(source).body if getattr(node, "name", None) == name)
    return ast.get_source_segment(source, node)


def main():
    original = (BASE / "infer.py").read_text()
    before, entry = original.split("def main():", 1)
    features = source_of(ROOT / "run_glm_drift.py", "style_features")
    punctuation = source_of(ROOT / "punctuation_features.py", "PunctuationFeatures")
    with np.load(ROOT / "artifacts/glm_cascade/glm_head.npz", allow_pickle=False) as checkpoint:
        parameters = repr({key: checkpoint[key].tolist() for key in checkpoint.files})
    extras = f"""
import re

from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

GLM_HEAD = {parameters}
A_FABLE = 0.10
B_OPUS = 1.90


{punctuation}


{features}


def predict_cascade(texts, classes, probabilities):
    classes = list(classes)
    glm = [classes.index(model) for model in GLM_HEAD["classes"]]
    other = [i for i in range(len(classes)) if i not in glm]
    fallback = np.asarray(classes)[np.asarray(other)[probabilities[:, other].argmax(axis=1)]]
    glm_mass = probabilities[:, glm].sum(axis=1)
    best_other_mass = probabilities[:, other].max(axis=1)
    veto = (A_FABLE * probabilities[:, classes.index("claude-fable-5")]
            + B_OPUS * probabilities[:, classes.index("claude-opus-5")])
    routed = (glm_mass > best_other_mass) & (glm_mass > veto)
    predicted = fallback.copy()
    if routed.any():
        features = style_features([texts[i] for i in np.flatnonzero(routed)])
        features = ((features - GLM_HEAD["mean"]) / GLM_HEAD["scale"]).clip(-8, 8)
        logits = features @ np.asarray(GLM_HEAD["coef"]) + GLM_HEAD["intercept"]
        predicted[routed] = np.asarray(GLM_HEAD["classes"])[(logits >= 0).astype(int)]
    print(f"GLM specialist routed {{routed.sum()}}/{{len(texts)}} rows", flush=True)
    return predicted


"""
    target = "    preds = np.asarray(classes)[p_final.argmax(axis=1)]"
    if entry.count(target) != 1:
        raise ValueError("Could not locate the original prediction rule")
    entry = entry.replace(target, "    preds = predict_cascade(texts, classes, p_final)")
    OUTPUT.mkdir(parents=True, exist_ok=True)
    (OUTPUT / "infer.py").write_text(before + extras + "def main():" + entry)
    metadata = json.loads((BASE / "kernel-metadata.json").read_text())
    metadata["id"] = "xingzhiyu111/name-that-llm-deberta120k-glm-veto-a010-b190"
    metadata["title"] = "Name That LLM DeBERTa120k GLM Veto A010 B190"
    assert metadata["is_private"] == "true"
    (OUTPUT / "kernel-metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")


if __name__ == "__main__":
    main()
