"""Compare the portable checkpoint with saved predictions on the fixed validation split."""

from pathlib import Path
import numpy as np
import pandas as pd
from infer import predict
from features import neighbors
from portable import load_views
import argparse


def main():
    p = argparse.ArgumentParser()
    p.add_argument("data", type=Path)
    p.add_argument("eval", type=Path)
    p.add_argument("--weights", type=Path, default=Path(__file__).parent / "weights")
    a = p.parse_args()
    va = pd.read_parquet(a.data, columns=["text", "id", "model"])
    with np.load(a.eval, allow_pickle=False) as e:
        assert np.array_equal(va.id.to_numpy(dtype=str), e["ids"])
        assert np.array_equal(va.model, e["labels"][e["y"]])
        raw, labels = predict(va.text, a.weights, False)
        z, labels2 = predict(va.text, a.weights, True)
        assert np.array_equal(labels, e["labels"]) and np.array_equal(labels, labels2)
        for actual, key in [(raw, "v2_200_raw"), (z, "v2_200_simknn")]:
            expected = e[key]
            np.testing.assert_allclose(actual, expected, atol=2e-5, rtol=1e-5)
            assert np.array_equal(expected.argmax(1), actual.argmax(1))
            print(
                key,
                "correct",
                int((actual.argmax(1) == e["y"]).sum()),
                "max absolute error",
                float(np.abs(actual - expected).max()),
            )
    demo = ["", "The brown fox.", "the brown fox!", "这是一个测试。", "123", "🌿"]
    x, _ = predict(demo, a.weights)
    assert np.isfinite(x).all() and not np.array_equal(x[1], x[2])
    assert neighbors([""] * 20).nnz == 0
    assert sum(len(v.vocabulary_) for v in load_views(a.weights)) == 180787
    print("PORTABLE_OK")


if __name__ == "__main__":
    main()
