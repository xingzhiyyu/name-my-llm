"""Portable vocabulary and IDF storage without sklearn object serialization."""

from pathlib import Path
import json
import numpy as np
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.preprocessing import normalize


class Frozen:
    def __init__(self, config, idf):
        config = dict(config)
        config["ngram_range"] = tuple(config["ngram_range"])
        self.vocabulary_ = {word: i for i, word in enumerate(config.pop("tokens"))}
        assert len(self.vocabulary_) == len(idf)
        self.cv = CountVectorizer(
            **config, vocabulary=self.vocabulary_, dtype=np.float32
        )
        self.idf = idf

    def transform(self, texts):
        x = self.cv.transform(texts)
        x.sort_indices()
        np.log(x.data, out=x.data)
        x.data += 1
        x.data *= self.idf[x.indices]
        return normalize(x, copy=False)


def load_views(folder):
    with np.load(Path(folder) / "views.npz", allow_pickle=False) as a:
        meta = json.loads(a["config"].tobytes().decode())
        assert len(meta) == 4
        return [Frozen(c, a[f"idf{i}"]) for i, c in enumerate(meta)]


def export(folder):
    import joblib

    d = Path(folder)
    vs = joblib.load(d / "linear_v2.joblib")
    meta = []
    arrays = {}
    for i, v in enumerate(vs):
        assert v.norm == "l2" and v.sublinear_tf and v.use_idf
        c = {
            k: getattr(v, k)
            for k in ("analyzer", "ngram_range", "lowercase", "token_pattern")
        }
        c["tokens"] = v.get_feature_names_out().tolist()
        meta.append(c)
        arrays[f"idf{i}"] = v.idf_
    np.savez_compressed(
        d / "views.npz",
        config=np.frombuffer(json.dumps(meta, ensure_ascii=False).encode(), np.uint8),
        **arrays,
    )


if __name__ == "__main__":
    import pandas as pd
    from features import encode
    from scipy import sparse

    d = Path(__file__).resolve().parent
    export(d)
    texts = pd.read_parquet(
        d / "official_val_540.parquet", columns=["text"]
    ).text.tolist()
    actual = encode(load_views(d), texts)
    delta = abs(actual - sparse.load_npz(d / "va.npz")).max()
    print("PORTABLE_MAX_FEATURE_ERROR", float(delta))
    assert delta < 1e-6
