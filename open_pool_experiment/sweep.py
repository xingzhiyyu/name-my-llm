"""Sweep centroid strength, then nested pool sizes, on the remote GPU."""
import json
import math
import time

import numpy as np
import pandas as pd
import torch
from scipy import sparse

from gpu_linear import ROOT, Store, fit, save_result

OUT = ROOT / 'strength_size_sweep'
STRENGTHS = [0, .25, .5, .75, 1, 1.25, 1.5]
SIZES = [245586, 180000, 120000, 60000, 30000, 18000]
BATCH_SIZE = 2048


class SweepStore(Store):
    def set_size(self, size):
        labels = np.empty(245586, dtype=np.int64)
        for shard in self.info['shards']:
            labels[np.load(self.root / shard['row_ids'])] = np.load(self.root / shard['y'])
        rng = np.random.default_rng(127)
        counts = np.bincount(labels)
        quotas = counts * size / counts.sum()
        take = quotas.astype(int)
        take[np.argsort(-(quotas - take), kind='stable')[:size - take.sum()]] += 1
        self.keep = np.zeros(len(labels), dtype=bool)
        for label, count in enumerate(take):
            self.keep[rng.permutation(np.flatnonzero(labels == label))[:count]] = True
        self.info['pool_counts'] = take.tolist()
        self.info['pool_rows'] = size
        assert self.keep.sum() == size

    def pool_batches(self, seed=42, batch_size=1024, shuffle=True):
        if not shuffle:
            yield from super().pool_batches(seed, batch_size, shuffle)
            return
        rng = np.random.default_rng(seed)
        remainder = None
        for index in rng.permutation(len(self.info['shards'])):
            shard = self.info['shards'][index]
            rows = np.flatnonzero(self.keep[np.load(self.root / shard['row_ids'])])
            if not len(rows):
                continue
            rows = rng.permutation(rows)
            x = sparse.load_npz(self.root / shard['path'])[rows]
            y = np.load(self.root / shard['y'])[rows]
            if remainder is not None:
                x = sparse.vstack([remainder[0], x], format='csr')
                y = np.concatenate([remainder[1], y])
            complete = len(y) // BATCH_SIZE * BATCH_SIZE
            for start in range(0, complete, BATCH_SIZE):
                yield x[start:start+BATCH_SIZE], y[start:start+BATCH_SIZE]
            remainder = (x[complete:], y[complete:])
        if remainder is not None and len(remainder[1]):
            yield remainder

    def expanded_centers(self, iterations=2):
        if not hasattr(self, '_fixed_centers'):
            self._fixed_centers = super().expanded_centers(iterations)
        return self._fixed_centers


def main():
    from shuffle_cache import shuffle
    torch.set_num_threads(4)
    OUT.mkdir(exist_ok=True)
    for stage in ['dev_full', 'final']:
        folder = ROOT / 'cache' / stage
        while not (folder / 'ready.json').exists():
            time.sleep(15)
        shuffle(stage)
    dev = SweepStore('dev_full')
    csv = OUT / 'development.csv'
    rows = pd.read_csv(csv).to_dict('records') if csv.exists() else []

    def run(phase, strength, size):
        existing = next((row for row in rows if row['phase'] == phase
                         and row['strength'] == strength and row['pool_rows'] == size), None)
        if existing is not None:
            return existing
        dev.set_size(size)
        _, _, _, result = fit(dev, strength, 3e-5, .75,
                              steps=math.ceil(size / BATCH_SIZE), report_every=40)
        row = dict(phase=phase, strength=strength, pool_rows=size, **result)
        print('SWEEP RESULT', json.dumps(row), flush=True)
        rows.append(row)
        pd.DataFrame(rows).to_csv(csv, index=False)
        return row

    strength = max([run('strength', value, SIZES[0]) for value in STRENGTHS],
                   key=lambda row: (row['balanced_accuracy'], row['macro_f1']))
    sizes = [strength] + [run('size', strength['strength'], size) for size in SIZES[1:]]
    winner = max(sizes, key=lambda row: (row['balanced_accuracy'], row['macro_f1']))
    (OUT / 'selected.json').write_text(json.dumps(winner, indent=2))
    del dev
    torch.cuda.empty_cache()
    final = SweepStore('final')
    final.set_size(int(winner['pool_rows']))
    steps = math.ceil(winner['pool_rows'] / BATCH_SIZE)
    w, bias, scores, result = fit(final, winner['strength'], 3e-5, .75, steps=steps)
    path = 'sweep_winner'
    save_result(path, final, dict(alpha=winner['strength'], reg=3e-5,
                                 pool_weight=.75, steps=steps), w, bias, scores, result)
    import shutil
    shutil.copytree(ROOT / 'results' / path, OUT / 'holdout', dirs_exist_ok=True)
    print('SWEEP COMPLETE', flush=True)


if __name__ == '__main__':
    main()
