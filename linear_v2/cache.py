from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import time, joblib, numpy as np, pandas as pd
from scipy import sparse
from features import fit, encode, neighbors
import os

os.chdir(Path(__file__).resolve().parent)


def init():
    global vs
    vs = joblib.load("linear_v2.joblib")


def work(task):
    i, texts = task
    x = encode(vs, texts)
    path = Path(f"cache/{i:03}.npz")
    tmp = path.with_suffix(".partial.npz")
    sparse.save_npz(tmp, x, compressed=False)
    tmp.replace(path)
    return x.nnz


if __name__ == "__main__":
    t = time.time()
    Path("cache").mkdir(exist_ok=True)
    tr, va, pool = [
        pd.read_parquet(p + ".parquet", columns=["text", "model"])
        for p in ("official_train_2159", "official_val_540", "open_pool_clean_200k")
    ]
    assert (len(tr), len(va), len(pool)) == (2159, 540, 200000)
    assert not set(va.text) & (set(tr.text) | set(pool.text))
    labels = sorted(tr.model.unique())
    assert len(labels) == 18 and set(pool.model) == set(labels)
    pool = pool.sample(frac=1.0, random_state=42)
    np.savez(
        "targets.npz",
        labels=np.array(labels, dtype=str),
        **{
            k: np.array([labels.index(i) for i in d.model])
            for k, d in [("tr", tr), ("va", va), ("pool", pool)]
        },
    )
    vs = fit(tr.text.tolist())
    print("dimensions", [len(v.vocabulary_) for v in vs], flush=True)
    joblib.dump(vs, "linear_v2.joblib", compress=3)
    from portable import export

    export(Path("."))
    with ProcessPoolExecutor(max_workers=4, initializer=init) as ex:
        jobs = [
            ex.submit(work, (i, pool.text.iloc[i * 1000 : (i + 1) * 1000].tolist()))
            for i in range(200)
        ]
        for k, d in [("tr", tr), ("va", va)]:
            sparse.save_npz(k + ".npz", encode(vs, d.text.tolist()), compressed=False)
            sparse.save_npz(k + "_neighbors.npz", neighbors(d.text.tolist()))
        for i, j in enumerate(jobs):
            nnz = j.result()
            if i % 10 == 9:
                print(
                    "batches",
                    i + 1,
                    "nnz",
                    nnz,
                    "elapsed",
                    round(time.time() - t),
                    flush=True,
                )
    print("CACHE_OK", flush=True)
