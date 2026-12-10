"""Independent CPU shard worker; no torch/CUDA import or full-corpus materialization."""
import json
import os
from pathlib import Path
import sys
import joblib
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy import sparse

root = Path(__file__).resolve().parent
worker, workers = map(int, sys.argv[1:3])
stage = sys.argv[3] if len(sys.argv) > 3 else 'final'
out = root / 'cache' / stage
tfidf = joblib.load(out / 'tfidf.joblib')
labels = sorted(pd.read_csv(root / 'train_split.csv').model.unique())
for i, batch in enumerate(pq.ParquetFile(root / 'data' / 'clean_pool.parquet').iter_batches(batch_size=2048, columns=['text', 'model'])):
    if i % workers != worker:
        continue
    frame = batch.to_pandas()
    path, ypath = out / f'pool_{i:04d}.npz', out / f'pool_{i:04d}_y.npy'
    ys = np.array([labels.index(value) for value in frame.model], dtype=np.int64)
    if path.exists() and ypath.exists():
        try:
            assert np.array_equal(np.load(ypath), ys)
            assert sparse.load_npz(path).shape[0] == len(ys)
            print(worker, 'reuse', i, flush=True)
            continue
        except (OSError, AssertionError, ValueError):
            pass
    x = tfidf.transform(frame.text).tocsr()
    temp = out / f'pool_{i:04d}.part.npz'
    sparse.save_npz(temp, x, compressed=False)
    os.replace(temp, path)
    np.save(ypath, ys)
    print(worker, 'cached', i, 'rows', len(ys), flush=True)
    del x, frame, batch
