"""Build disk-backed TF-IDF shards remotely; never fit on external metadata."""
import gc
import json
from pathlib import Path
import time

import joblib
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion
from gpu_kmeans import kmeans

ROOT = Path(__file__).resolve().parent
LABELS = sorted(pd.read_csv(ROOT / 'train_split.csv').model.unique())


def features():
    return FeatureUnion([
        ('char', TfidfVectorizer(analyzer='char', ngram_range=(2, 5), min_df=2,
                                max_features=50000, sublinear_tf=True, dtype=np.float32)),
        ('word', TfidfVectorizer(analyzer='word', ngram_range=(1, 2), min_df=2,
                                max_features=30000, sublinear_tf=True, dtype=np.float32)),
    ])


def stage(name, official, probe, pool_file):
    out = ROOT / 'cache' / name
    out.mkdir(parents=True, exist_ok=True)
    if (out / 'ready.json').exists():
        print(name, 'cache ready', flush=True)
        return
    started = time.time()
    print(name, 'fitting TF-IDF on', len(official), 'official rows', flush=True)
    tfidf = features()
    x = tfidf.fit_transform(official.text).tocsr()
    xp = tfidf.transform(probe.text).tocsr()
    sparse.save_npz(out / 'official.npz', x, compressed=False)
    sparse.save_npz(out / 'probe.npz', xp, compressed=False)
    official.to_csv(out / 'official.csv', index=False)
    probe.to_csv(out / 'probe.csv', index=False)
    np.save(out / 'official_y.npy', np.array([LABELS.index(v) for v in official.model]))
    np.save(out / 'probe_y.npy', np.array([LABELS.index(v) for v in probe.model]))
    joblib.dump(tfidf, out / 'tfidf.joblib')
    print(name, 'fitting text-only centroids', flush=True)
    np.save(out / 'official_centers.npy', kmeans(x, 120))
    np.save(out / 'probe_centers.npy', kmeans(xp, 30))
    del x, xp
    gc.collect()
    shards = []
    pool_counts = np.zeros(len(LABELS), dtype=np.int64)
    pool_rows = 0
    for i, batch in enumerate(pq.ParquetFile(pool_file).iter_batches(batch_size=2048, columns=['id', 'text', 'model'])):
        frame = batch.to_pandas()
        matrix = tfidf.transform(frame.text).tocsr()
        ys = np.array([LABELS.index(v) for v in frame.model], dtype=np.int64)
        np.save(out / f'pool_{i:04d}_y.npy', ys)
        sparse.save_npz(out / f'pool_{i:04d}.npz', matrix, compressed=False)
        shards.append({'path': f'pool_{i:04d}.npz', 'y': f'pool_{i:04d}_y.npy', 'rows': len(frame)})
        pool_counts += np.bincount(ys, minlength=len(LABELS))
        pool_rows += len(frame)
        if i % 5 == 0:
            print(f'{name}: cached {pool_rows} pool rows, {time.time()-started:.0f}s', flush=True)
        del matrix, frame, batch
    info = {'stage': name, 'labels': LABELS, 'n_features': sum(len(v.vocabulary_) for _, v in tfidf.transformer_list),
            'official_rows': len(official), 'probe_rows': len(probe), 'pool_rows': pool_rows,
            'pool_counts': pool_counts.tolist(), 'shards': shards, 'seconds': time.time()-started,
            'tfidf_fit': 'official fitting text only; vocabulary and IDF frozen for pool/probe'}
    (out / 'ready.json').write_text(json.dumps(info, indent=2))
    print('READY', json.dumps({k: v for k, v in info.items() if k != 'shards'}), flush=True)


def main():
    original = pd.read_csv(ROOT / 'train_split.csv')
    internal = pd.read_csv(ROOT / 'internal_split.csv')
    assert original.id.tolist() == internal.id.tolist()
    mask = internal.internal_split.eq('fit')
    stage('dev', original[mask].copy(), original[~mask].copy(), ROOT / 'data' / 'pilot_18k.parquet')
    stage('final', original, pd.read_csv(ROOT / 'validation_split.csv'), ROOT / 'data' / 'clean_pool.parquet')


if __name__ == '__main__':
    from filelock import FileLock
    with FileLock(str(ROOT / 'prepare.lock')):
        main()
