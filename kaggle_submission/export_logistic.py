"""Export portable weights from artifacts/linear/word_char_logistic.joblib and verify parity."""
import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.preprocessing import normalize

MODEL_PATH = Path("artifacts/linear/word_char_logistic.joblib")
VAL_SPLIT_PATH = Path("artifacts/mlp/validation_split.csv")
VAL_PRED_PATH = Path("artifacts/linear/word_char_logistic_predictions.csv")
DATASET_DIR = Path("kaggle_submission/logistic_dataset")


def extract_portable():
    DATASET_DIR.mkdir(parents=True, exist_ok=True)
    pipeline = joblib.load(MODEL_PATH)
    tfidf_union = pipeline.named_steps["tfidf"]
    clf = pipeline.named_steps["classifier"]

    transformers = dict(tfidf_union.transformer_list)
    char_vec = transformers["char"]
    word_vec = transformers["word"]

    vocab_payload = {
        "char_vocab": {k: int(v) for k, v in char_vec.vocabulary_.items()},
        "word_vocab": {k: int(v) for k, v in word_vec.vocabulary_.items()},
        "model_type": "pure_word_char_logistic",
        "C": float(clf.C),
    }
    (DATASET_DIR / "vocab.json").write_text(json.dumps(vocab_payload, ensure_ascii=False))

    np.savez_compressed(
        DATASET_DIR / "portable_model.npz",
        char_idf=char_vec.idf_.astype(np.float64),
        word_idf=word_vec.idf_.astype(np.float64),
        coef=clf.coef_.astype(np.float64),
        intercept=clf.intercept_.astype(np.float64),
        classes=np.array(clf.classes_, dtype=object),
    )
    print("Saved portable pure logistic weights to", DATASET_DIR)


def portable_tfidf(texts, char_vocab, word_vocab, char_idf, word_idf):
    char_cv = CountVectorizer(
        analyzer="char",
        ngram_range=(2, 5),
        lowercase=True,
        vocabulary=char_vocab,
        dtype=np.float64,
    )
    word_cv = CountVectorizer(
        analyzer="word",
        ngram_range=(1, 2),
        lowercase=True,
        token_pattern=r"(?u)\b\w\w+\b",
        vocabulary=word_vocab,
        dtype=np.float64,
    )

    def _transform(cv, idf):
        mat = cv.transform(texts).astype(np.float64)
        if mat.nnz > 0:
            mat.data = 1.0 + np.log(mat.data)
        mat = mat @ sparse.diags(idf, format="csr")
        return normalize(mat, norm="l2", copy=False)

    return sparse.hstack([_transform(char_cv, char_idf), _transform(word_cv, word_idf)], format="csr")


def verify():
    pipeline = joblib.load(MODEL_PATH)
    val_df = pd.read_csv(VAL_SPLIT_PATH)
    ref_df = pd.read_csv(VAL_PRED_PATH)

    vocab_payload = json.loads((DATASET_DIR / "vocab.json").read_text())
    weights = np.load(DATASET_DIR / "portable_model.npz", allow_pickle=True)

    texts = val_df["text"].fillna("").astype(str).tolist()
    x_ref = pipeline.named_steps["tfidf"].transform(texts)
    x_port = portable_tfidf(
        texts,
        vocab_payload["char_vocab"],
        vocab_payload["word_vocab"],
        weights["char_idf"],
        weights["word_idf"],
    )
    max_tfidf_diff = abs(x_ref - x_port).max()

    scores = x_port @ weights["coef"].T + weights["intercept"]
    preds = weights["classes"][np.argmax(scores, axis=1)]
    matches = int((preds == ref_df["predicted_model"].to_numpy()).sum())
    print(f"Max TF-IDF diff: {max_tfidf_diff:.3e}")
    print(f"Validation prediction parity: {matches}/{len(ref_df)}")
    assert max_tfidf_diff < 1e-12, f"TF-IDF mismatch: {max_tfidf_diff}"
    assert matches == len(ref_df), f"Prediction mismatch: {matches}/{len(ref_df)}"


if __name__ == "__main__":
    extract_portable()
    verify()
