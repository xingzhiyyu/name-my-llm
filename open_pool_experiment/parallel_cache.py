"""Finish full-pool cache with four bounded-memory CPU workers."""
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import numpy as np
import pyarrow.parquet as pq
import psutil
import shutil

root = Path(__file__).resolve().parent
stage = sys.argv[1] if len(sys.argv)>1 else 'final'
out = root/'cache'/stage
out.mkdir(parents=True,exist_ok=True)
if stage != 'final':
    for file in (root/'cache'/'dev').iterdir():
        if file.name.startswith(('official','probe','tfidf')):
            shutil.copy2(file,out/file.name)
workers = 4
children, logs = [], []
for i in range(workers):
    log = (root / 'logs' / f'cache_worker_{i}.log').open('w', encoding='utf-8')
    logs.append(log)
    env = dict(os.environ, OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1')
    children.append(subprocess.Popen([sys.executable, '-u', str(root/'cache_worker.py'), str(i), str(workers),stage],
                                      cwd=root, env=env, stdout=log, stderr=subprocess.STDOUT))
while any(child.poll() is None for child in children):
    folder = out
    print('complete shards', len(list(folder.glob('pool_????.npz'))),
          'available RAM GB', round(psutil.virtual_memory().available/1e9, 2), flush=True)
    time.sleep(15)
for child in children:
    if child.returncode:
        raise RuntimeError(f'Cache worker {child.pid} failed with {child.returncode}')
for log in logs:
    log.close()
labels = json.loads((root/'cache'/'dev'/'ready.json').read_text())['labels']
counts = np.zeros(len(labels), dtype=np.int64)
shards = []
for path in sorted(out.glob('pool_????.npz')):
    ypath = path.with_name(path.stem + '_y.npy')
    y = np.load(ypath)
    counts += np.bincount(y, minlength=len(labels))
    shards.append({'path': path.name, 'y': ypath.name, 'rows': len(y)})
expected = pq.ParquetFile(root/'data'/'clean_pool.parquet').metadata.num_rows
assert int(counts.sum()) == expected == 245586
base_info=json.loads((root/'cache'/('dev' if stage!='final' else 'final')/'ready.json').read_text())
info = {'stage': stage, 'labels': labels, 'n_features': 80000, 'official_rows': base_info['official_rows'], 'probe_rows': base_info['probe_rows'],
        'pool_rows': expected, 'pool_counts': counts.tolist(), 'shards': shards,
        'tfidf_fit': 'official fitting text only; vocabulary and IDF frozen for pool/probe'}
(out/'ready.json').write_text(json.dumps(info, indent=2))
print('FULL CACHE READY', expected, 'rows;', len(shards), 'shards', flush=True)
