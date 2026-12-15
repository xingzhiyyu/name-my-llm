"""Inference for a complete collection, with optional text-only SimKNN centering."""

from pathlib import Path
import argparse
from portable import load_views
import numpy as np
import pandas as pd
from features import encode, neighbors


def predict(texts, folder, center=True):
    texts = list(texts)
    if not texts:
        raise ValueError("No texts")
    folder = Path(folder)
    vs = load_views(folder)
    with np.load(folder / "linear_v2.npz", allow_pickle=False) as f:
        w, b, labels = f["w"], f["bias"], f["labels"]
    assert (
        w.shape == (sum(len(v.vocabulary_) for v in vs), 18) and len(set(labels)) == 18
    )
    z = np.vstack(
        [encode(vs, texts[i : i + 512]) @ w for i in range(0, len(texts), 512)]
    )
    if center:
        z -= neighbors(texts) @ z
    z += b
    assert z.shape == (len(texts), 18) and np.isfinite(z).all()
    return z, labels


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("input", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument(
        "--weights", type=Path, default=Path(__file__).resolve().parent / "weights"
    )
    p.add_argument("--raw", action="store_true")
    a = p.parse_args()
    df = (
        pd.read_parquet(a.input)
        if a.input.suffix == ".parquet"
        else pd.read_csv(a.input, dtype={"id": str})
    )
    z, labels = predict(df.text.fillna(""), a.weights, not a.raw)
    result = pd.DataFrame(z, columns=labels)
    result.insert(0, "model", labels[z.argmax(1)])
    if "id" in df:
        result.insert(0, "id", df.id.to_numpy())
    result.to_csv(a.output, index=False)
