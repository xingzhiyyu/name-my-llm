"""Kaggle inference script for Name That LLM:
Temp-calibrated PoE + Unsupervised Sinkhorn blend of:
  1) TF-IDF + K-Means centering (alpha=1.0) Linear 120k
  2) DeBERTa-v3-base fine-tuned on 120k Open Pool + official train
"""
import gc
import json
import os
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from scipy import sparse
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.preprocessing import normalize
from transformers import AutoModelForSequenceClassification, AutoTokenizer

T_LIN = 0.4275
T_DEB = 1.2099
W_DEB = 0.60
SINKHORN_ITERS = 30
SINKHORN_MIN_ROWS = 100
DEBERTA_MAX_LEN = 512
DEBERTA_BATCH_SIZE = 24


def find_input_file(filename: str, env_dir_key: str | None = None) -> Path:
    if env_dir_key and os.environ.get(env_dir_key):
        p = Path(os.environ[env_dir_key])
        if p.is_file():
            return p
        cand = p / filename
        if cand.exists():
            return cand
        raise FileNotFoundError(f"Expected {filename} under {p}")

    root = Path("/kaggle/input")
    direct_candidates = [
        root / "name-that-llm" / filename,
        root / "competitions" / "name-that-llm" / filename,
        root / "name-that-llm-open-pool-120k-weights" / filename,
        root / "datasets" / "xingzhiyu111" / "name-that-llm-open-pool-120k-weights" / filename,
        root / "name-that-llm-deberta-pool120k-weights" / filename,
        root / "datasets" / "xingzhiyu111" / "name-that-llm-deberta-pool120k-weights" / filename,
    ]
    for path in direct_candidates:
        if path.exists():
            return path
    matches = sorted(root.rglob(filename))
    if not matches:
        raise FileNotFoundError(f"Could not find {filename} under {root}")
    return matches[0]


def softmax(z: np.ndarray) -> np.ndarray:
    z = z.astype(np.float64)
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def sinkhorn(probs: np.ndarray, n_iter: int = SINKHORN_ITERS) -> np.ndarray:
    q = np.clip(probs.astype(np.float64), 1e-12, None)
    num_classes = q.shape[1]
    for _ in range(n_iter):
        q /= q.mean(axis=0, keepdims=True) * num_classes
        q /= q.sum(axis=1, keepdims=True)
    return q


def build_tfidf(texts, char_vocab, word_vocab, char_idf, word_idf):
    char_cv = CountVectorizer(
        analyzer="char",
        ngram_range=(2, 5),
        lowercase=True,
        vocabulary=char_vocab,
        dtype=np.float32,
    )
    word_cv = CountVectorizer(
        analyzer="word",
        ngram_range=(1, 2),
        lowercase=True,
        token_pattern=r"(?u)\b\w\w+\b",
        vocabulary=word_vocab,
        dtype=np.float32,
    )

    def _transform(cv, idf):
        mat = cv.transform(texts).astype(np.float32)
        if mat.nnz > 0:
            mat.data = 1.0 + np.log(mat.data)
        mat = mat @ sparse.diags(idf, format="csr")
        return normalize(mat, norm="l2", copy=False)

    return sparse.hstack([_transform(char_cv, char_idf), _transform(word_cv, word_idf)], format="csr")


def predict_linear_logits(x, coef, intercept, alpha):
    raw_scores = x @ coef.T
    if x.shape[0] <= 30:
        return raw_scores + intercept

    norm = np.asarray(x.multiply(x).sum(axis=1)).ravel()
    rows = np.arange(x.shape[0])
    best_inertia = float("inf")
    correction = None
    for seed in (42, 43, 44):
        rng = np.random.default_rng(seed)
        centers = x[rng.choice(len(rows), 30, replace=False)].toarray()
        previous = None
        for _ in range(60):
            distances = norm[:, None] + (centers ** 2).sum(1) - 2 * (x @ centers.T)
            labels = distances.argmin(axis=1)
            if np.array_equal(labels, previous):
                break
            previous = labels
            membership = sparse.csr_matrix(
                (np.ones(len(rows), dtype=np.float32), (labels, rows)), shape=(30, len(rows))
            )
            counts = np.bincount(labels, minlength=30)
            used = counts > 0
            centers[used] = (membership @ x).toarray()[used] / counts[used, None]
        distances = norm[:, None] + (centers ** 2).sum(1) - 2 * (x @ centers.T)
        labels = distances.argmin(axis=1)
        inertia = distances[rows, labels].sum()
        if inertia < best_inertia:
            best_inertia = inertia
            correction = (centers @ coef.T)[labels]
    return raw_scores - alpha * correction + intercept


def predict_deberta_logits(texts, model_dir: Path, target_classes: list[str]) -> np.ndarray:
    force_cpu = os.environ.get("FORCE_CPU", "0") == "1"
    device = torch.device(
        "cpu" if force_cpu
        else ("cuda" if torch.cuda.is_available()
              else ("mps" if hasattr(torch.backends, "mps") and torch.backends.mps.is_available() else "cpu"))
    )
    dtype = torch.float16 if device.type == "cuda" else torch.float32
    batch_size = DEBERTA_BATCH_SIZE if device.type != "cpu" else 8
    print(f"Loading DeBERTa 120k from {model_dir} on {device} (dtype={dtype}, bs={batch_size})", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(model_dir, use_fast=False, local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_dir, torch_dtype=dtype, local_files_only=True
    )
    model.to(device)
    model.eval()

    id2label = {int(k): v for k, v in model.config.id2label.items()}
    deb_classes = [id2label[i] for i in range(len(id2label))]
    assert set(deb_classes) == set(target_classes), (
        f"Class set mismatch: {set(deb_classes)} vs {set(target_classes)}"
    )
    col_perm = [deb_classes.index(c) for c in target_classes]

    order = np.argsort([len(t) for t in texts], kind="stable")
    n = len(texts)
    logits = np.zeros((n, len(target_classes)), dtype=np.float32)

    with torch.inference_mode():
        for start in range(0, n, batch_size):
            idx = order[start : start + batch_size]
            batch_texts = [texts[i] for i in idx]
            enc = tokenizer(
                batch_texts,
                padding=True,
                pad_to_multiple_of=8,
                truncation=True,
                max_length=DEBERTA_MAX_LEN,
                return_token_type_ids=False,
                return_tensors="pt",
            )
            enc = {k: v.to(device) for k, v in enc.items()}
            out = model(**enc).logits.float().cpu().numpy()
            logits[idx] = out[:, col_perm]
            if (start // batch_size) % 25 == 0 and start > 0:
                print(f"DeBERTa progress: {min(start + batch_size, n)}/{n}", flush=True)

    return logits


def predict_blend(texts, vocab_path: Path, npz_path: Path, deberta_dir: Path):
    """Return aligned class names and the existing blend's probabilities."""
    vocab = json.loads(vocab_path.read_text(encoding="utf-8"))
    with np.load(npz_path) as weights:
        classes = [str(c) for c in weights["classes"]]

    # Run DeBERTa first and free memory before TF-IDF/BLAS operations
    z_deb = predict_deberta_logits(texts, deberta_dir, classes)
    gc.collect()
    print(f"DeBERTa 120k logits computed: shape={z_deb.shape}, std={z_deb.std():.3f}", flush=True)

    with np.load(npz_path) as weights:
        x = build_tfidf(
            texts,
            vocab["char_vocab"],
            vocab["word_vocab"],
            weights["char_idf"],
            weights["word_idf"],
        )
        z_lin = predict_linear_logits(x, weights["coef"], weights["intercept"], vocab["alpha"])
    print(f"Linear logits computed: shape={z_lin.shape}, std={z_lin.std():.3f}", flush=True)

    p_lin = softmax(z_lin / T_LIN)
    p_deb = softmax(z_deb / T_DEB)
    log_poe = W_DEB * np.log(np.clip(p_deb, 1e-12, 1.0)) + (1.0 - W_DEB) * np.log(np.clip(p_lin, 1e-12, 1.0))
    p_blend = softmax(log_poe)

    if len(texts) >= SINKHORN_MIN_ROWS:
        p_final = sinkhorn(p_blend, n_iter=SINKHORN_ITERS)
        print(f"Applied unsupervised Sinkhorn ({SINKHORN_ITERS} iters) on {len(texts)} rows", flush=True)
    else:
        p_final = p_blend
        print(f"Skipped Sinkhorn because n={len(texts)} < {SINKHORN_MIN_ROWS}", flush=True)

    return classes, p_final



import re

from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

GLM_HEAD = {'classes': ['glm-5.3', 'glm-5.3-flash'], 'mean': [4.647180551798731, 0.806165900189137, 5.237308871253004, 1.7365648223511525, 23.43080704018204, 6.171386730136303, 22.345833333333335, 24.754166666666666, 0.08766688196387447, 0.04603441537718354, 7.593132089505982e-05, 0.0003530349141264993, 7.925474792944671e-05, 7.925474792944671e-05, 7.22543352601156e-05, 0.006176057139411047, 0.4203079933901811, 0.0030237648495277983, 0.0, 0.0, 0.0, 0.0, 0.0, 0.7958333333333333, 2.211220747977495, 0.029166666666666667, 0.06253678152958551, 0.0, 0.0, 0.0, 0.0, 0.4125, 0.7196572137375673, 0.6375, 1.7842365689575672, 0.1, 0.33005883544683456, 0.625, 1.1508414909243583, 0.0, 0.0, 6.489126491546631], 'scale': [0.5143851398452658, 0.09097184379136698, 0.4785016337596322, 0.3951743134196893, 14.083036650757249, 3.324568978972231, 16.00160093987126, 15.706221675041885, 0.029078786887425018, 0.01135021221033705, 0.0009281328325568499, 0.002182178441395904, 0.0008750379405257051, 0.0008750379405257051, 0.0011170249157326792, 0.009838012836811088, 0.08132675022652888, 0.0097260558770067, 1.0, 1.0, 1.0, 1.0, 1.0, 0.40309135303165267, 1.5326220432354487, 0.16827350421923906, 0.37561972381249975, 1.0, 1.0, 1.0, 1.0, 0.49228421668788047, 1.0515531211532358, 0.4807221130757352, 2.004704950039951, 0.30000000000000043, 1.1350344133313381, 0.4841229182759271, 1.1062761831271255, 1.0, 1.0, 0.4945156231014287], 'coef': [0.03047980114359617, -0.003473733937414136, 0.037479438453614906, 0.0455526278686929, -0.005051609409233231, -0.0825941827025226, 0.0016367426876369147, 0.012568422610501789, -0.051475564866909095, 0.015227248384120292, -0.04508765185960482, -0.00035580393628165634, -0.050529882621975816, -0.050529882621975816, 0.037878804958501176, 0.008094133468214647, -0.04016264278485047, 0.05409694403713073, 0.0, 0.0, 0.0, 0.0, 0.0, -0.03323935895392038, -0.03782143676666445, -0.041487074122142295, -0.04622978682072703, 0.0, 0.0, 0.0, 0.0, 0.07553844720461826, 0.03851444066879863, 0.06011114638541203, 0.0024212714173788524, 0.0034089017436682192, -0.039509105340779886, 0.01854159354589512, -0.011193608627403626, 0.0, 0.0, 0.037470242068810215], 'intercept': -0.0011928436987668455}
A_FABLE = 0.10
B_OPUS = 1.90


class PunctuationFeatures(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None):
        return self

    def get_feature_names_out(self, input_features=None):
        names = ['curly_apostrophe', 'curly_double_quote', 'em_dash',
                 'spaced_em_dash', 'spaced_en_dash', 'spaced_hyphen',
                 'semicolon', 'straight_apostrophe', 'straight_quote',
                 'colon', 'newline']
        return np.array([f'{n}_{suffix}' for n in names
                         for suffix in ['present', 'per_1000_chars']] + ['log_length'])

    def transform(self, X):
        rows = []
        for text in X:
            counts = [text.count('’') + text.count('‘'),
                      text.count('“') + text.count('”'), text.count('—'),
                      len(re.findall(r'\s—\s', text)),
                      len(re.findall(r'\s–\s', text)),
                      len(re.findall(r'\s-\s', text)), text.count(';'),
                      text.count("'"), text.count('"'), text.count(':'),
                      text.count('\n')]
            rows.append([v for c in counts for v in
                         [float(c > 0), c * 1000 / max(len(text), 1)]]
                        + [np.log1p(len(text))])
        return np.asarray(rows, dtype=np.float32)


def style_features(texts):
    rows = []
    for text in texts:
        words = re.findall(r"[^\W\d_]+", text.lower())
        lines = re.split(r"[.!?]+(?:\s+|$)", text)
        lens = np.array([len(line.split()) for line in lines if line.strip()] or [0])
        n = max(len(words), 1)
        rows.append([
            np.log1p(n), len(set(words)) / n, sum(map(len, words)) / n,
            np.log1p(len(lens)), lens.mean(), lens.std(), lens[0], lens[-1],
            *(text.count(p) / n for p in ",.!?()/-"),
            sum(word in ENGLISH_STOP_WORDS for word in words) / n,
            len(re.findall(r"\d+", text)) / n,
            int(bool(re.search(r"(?m)^\s*(?:#|[-*+]\s)|\*\*", text))),
        ])
    return np.column_stack([rows, PunctuationFeatures().transform(texts)])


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
    print(f"GLM specialist routed {routed.sum()}/{len(texts)} rows", flush=True)
    return predicted


def main():
    test_path = find_input_file("test.csv", env_dir_key="LOCAL_TEST_CSV")
    vocab_path = find_input_file("vocab.json", env_dir_key="LOCAL_LINEAR_DIR")
    npz_path = find_input_file("portable_model.npz", env_dir_key="LOCAL_LINEAR_DIR")
    deberta_dir = find_input_file("model.safetensors", env_dir_key="LOCAL_DEBERTA_DIR").parent

    test = pd.read_csv(test_path, dtype={"id": str})
    texts = test["text"].fillna("").tolist()
    print(f"Loaded {len(test)} test rows from {test_path}", flush=True)

    classes, p_final = predict_blend(texts, vocab_path, npz_path, deberta_dir)

    preds = predict_cascade(texts, classes, p_final)
    assert test["id"].is_unique and len(preds) == len(test)

    output = Path(os.environ.get("LOCAL_OUTPUT_PARQUET", "/kaggle/working/submission.parquet"))
    output.parent.mkdir(parents=True, exist_ok=True)
    sub = pd.DataFrame({"id": test["id"], "model": preds})
    sub.to_parquet(output, index=False)
    print(f"Wrote {len(sub)} predictions to {output}", flush=True)
    print("Predicted class counts:\n", sub["model"].value_counts().sort_index().to_string(), flush=True)


if __name__ == "__main__":
    main()
