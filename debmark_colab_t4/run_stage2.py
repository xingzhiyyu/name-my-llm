"""Run Stage 2 (official 3 epochs) from ModelScope best_s1.safetensors without re-encoding 200k."""
import json
import os
import sys
from pathlib import Path
import pyarrow.parquet as pq

root = Path('/content/debmark_large_dsw')
os.chdir(root)
sys.path.insert(0, str(root))

import dataset
from fetch import digest

hashes = json.loads(Path('data/files.json').read_text())
for name, n in [('official_train_2159.parquet', 2159), ('official_val_540.parquet', 540)]:
    p = Path('data') / name
    assert digest(p) == hashes[name] and pq.ParquetFile(p).metadata.num_rows == n, name

tr, va = [pq.read_table(Path('data') / name, columns=['prompt_id', 'model']) for name in ['official_train_2159.parquet', 'official_val_540.parquet']]
assert set(tr['prompt_id'].to_pylist()).isdisjoint(va['prompt_id'].to_pylist())
labels = sorted(set(tr['model'].to_pylist()))
assert len(labels) == 18 and set(labels) == set(va['model'].to_pylist())
print('Official split verified: 2159 / 540, 18 labels', flush=True)

out = root / 'run'
assert (out / 'best_s1.safetensors').exists(), 'Missing best_s1.safetensors'
b1 = json.loads((out / 'best_s1.json').read_text())
assert (out / 'settings.json').exists(), 'Missing settings.json'
assert not (out / 'resume.pt').exists(), 'Remove stage 1 resume.pt so stage 2 loads best_s1.safetensors cleanly'

src = Path('train.py').read_text()
old_block = "    best={}\n    start_stage=1\n"
new_block = (
    "    _b1 = json.loads((out / 'best_s1.json').read_text())\n"
    "    best = {1: dict(rank=[_b1['mixed']['ba'], -_b1['mixed']['loss']], metrics=_b1)}\n"
    "    start_stage = 2\n"
)
assert old_block in src, 'Could not locate start_stage block in train.py'
src = src.replace(old_block, new_block, 1)

dataset.validate = lambda: labels
sys.argv = ['train.py', '--freeze-words', '--tokens', '2304', '--epochs', '1', '--official', '3']
ns = {'__name__': '__main__', '__file__': str(root / 'train.py')}
exec(compile(src, 'train.py', 'exec'), ns)
