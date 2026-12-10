"""Train the 120k Open Pool MLP on Mac CPU using sparse input batches."""
import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy import sparse
from sklearn.metrics import confusion_matrix
from torch.nn import functional as F

from gpu_linear import metrics
from train_mlp_pool import CenteredMLP

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / 'artifacts/open_pool_remote'
OUT = BASE / 'mlp_120k_local'
BATCH_SIZE = 2048
MIX_ROUNDS = 10


def prepare():
    import joblib
    import pyarrow.parquet as pq
    from concurrent.futures import ProcessPoolExecutor

    OUT.mkdir(exist_ok=True)
    pool = pq.ParquetFile(ROOT / 'data_sources/open_pool_v18/ntl_open_pool.parquet')
    train = pd.read_csv(ROOT / 'artifacts/mlp/train_split.csv')
    labels = sorted(train.model.unique())
    all_labels = pd.Categorical(pool.read(columns=['model']).column(0).to_pandas(),
                                categories=labels).codes
    counts = np.bincount(all_labels)
    quotas = counts * 120000 / len(all_labels)
    take = quotas.astype(int)
    take[np.argsort(-(quotas - take), kind='stable')[:120000 - take.sum()]] += 1
    rng = np.random.default_rng(127)
    selected = np.zeros(len(all_labels), dtype=bool)
    for label, count in enumerate(take):
        selected[rng.permutation(np.flatnonzero(all_labels == label))[:count]] = True
    assert selected.sum() == 120000
    tfidf = joblib.load(BASE / 'results/preprocessing/tfidf.joblib')
    manifest = []
    offset = 0
    with ProcessPoolExecutor(max_workers=4, initializer=init_worker, initargs=(tfidf,)) as executor:
        for i, batch in enumerate(pool.iter_batches(batch_size=4096, columns=['text'])):
            end = offset + len(batch)
            indices = np.flatnonzero(selected[offset:end])
            path = OUT / f'pool_{i:03d}.npz'
            if not path.exists() or not path.with_suffix('.npy').exists():
                texts = batch.column(0).take(indices).to_pylist()
                future = executor.submit(cache, path, texts, all_labels[offset:end][indices])
                manifest.append((path, future))
            else:
                manifest.append((path, None))
            offset = end
        for i, (_, future) in enumerate(manifest, 1):
            if future is not None:
                future.result()
            if i % 10 == 0 or i == len(manifest):
                print(f'TF-IDF shards {i}/{len(manifest)}', flush=True)
    return tfidf, train, labels, take, [path for path, _ in manifest]


def init_worker(tfidf):
    global vectorizer
    vectorizer = tfidf


def cache(path, texts, labels):
    x = vectorizer.transform(texts).tocsr()
    # Publish the sparse matrix atomically so a restarted run can reuse shards.
    temp = path.with_suffix('.part.npz')
    sparse.save_npz(temp, x, compressed=False)
    np.save(path.with_suffix('.npy'), labels)
    temp.replace(path)


def csr(x):
    return torch.sparse_csr_tensor(x.indptr, x.indices, x.data, size=x.shape)


def assign(x, centers, norms):
    return torch.as_tensor((norms - 2 * (x @ centers.T)).argmin(1))


def mixed_batches(shards, rng):
    # Each minibatch takes rows from all shards. Cache bounded-size round groups
    # of portions so that source-sorted input files cannot dominate a batch.
    orders = [rng.permutation(len(np.load(path.with_suffix('.npy')))) for path in shards]
    for round_id in range(MIX_ROUNDS):
        parts = []
        labels = []
        for path, order in zip(shards, orders):
            indices = order[len(order)*round_id//MIX_ROUNDS:len(order)*(round_id+1)//MIX_ROUNDS]
            parts.append(sparse.load_npz(path)[indices])
            labels.append(np.load(path.with_suffix('.npy'))[indices])
        x = sparse.vstack(parts, format='csr')
        y = np.concatenate(labels).astype(np.int64)
        permutation = rng.permutation(len(y))
        for start in range(0, len(y), BATCH_SIZE):
            indices = permutation[start:start+BATCH_SIZE]
            yield x[indices], y[indices]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--epochs', type=int, default=1)
    parser.add_argument('--hidden', type=int, default=128)
    parser.add_argument('--lr', type=float, default=.003)
    parser.add_argument('--schedule', choices=['constant', 'cosine'], default='constant')
    parser.add_argument('--min-lr', type=float, default=.0001)
    parser.add_argument('--name', default='mixed')
    args = parser.parse_args()
    if args.epochs < 1 or args.hidden < 1 or args.lr <= 0:
        parser.error('epochs, hidden and lr must be positive')
    if args.schedule == 'cosine' and not 0 <= args.min_lr <= args.lr:
        parser.error('cosine min-lr must be between zero and lr')
    torch.manual_seed(42)
    torch.set_num_threads(4)
    tfidf, train, labels, counts, shards = prepare()
    train_x = tfidf.transform(train.text).tocsr()
    train_y = pd.Categorical(train.model, categories=labels).codes.astype(np.int64)
    center_dir = BASE / 'results/preprocessing'
    centers = np.load(center_dir / 'expanded_centers.npy')
    norms = (centers ** 2).sum(1)
    train_assignments = assign(train_x, centers, norms)
    center_tensor = torch.from_numpy(centers)
    model = CenteredMLP(train_x.shape[1], len(labels), hidden=args.hidden)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=.01)
    sizes = [len(np.load(path.with_suffix('.npy'), mmap_mode='r')) for path in shards]
    steps_per_epoch = sum(
        math.ceil(sum(n * (r + 1) // MIX_ROUNDS - n * r // MIX_ROUNDS for n in sizes) / BATCH_SIZE)
        for r in range(MIX_ROUNDS)
    )
    total_steps = steps_per_epoch * args.epochs
    scheduler = (torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=total_steps - 1, eta_min=args.min_lr
    ) if args.schedule == 'cosine' else None)
    step = 0
    rng = np.random.default_rng(42)
    class_weights = torch.tensor(counts.sum() / (len(labels) * counts), dtype=torch.float32)
    valid = pd.read_csv(ROOT / 'artifacts/mlp/validation_split.csv')
    x = tfidf.transform(valid.text).tocsr()
    probe_centers = np.load(center_dir / 'probe_centers.npy')
    y = pd.Categorical(valid.model, categories=labels).codes
    lr_rows = []
    for epoch in range(args.epochs):
        seen = 0
        batch_number = 0
        epoch_loss = 0.0
        lr_start = optimizer.param_groups[0]['lr']
        for pool_x, pool_y in mixed_batches(shards, rng):
            batch_number += 1
            ox = rng.integers(0, len(train_y), size=512)
            batch = sparse.vstack([train_x[ox], pool_x], format='csr')
            assignments = torch.cat([train_assignments[ox], assign(pool_x, centers, norms)])
            optimizer.zero_grad(set_to_none=True)
            scores = model(csr(batch), center_tensor, assignments)
            off_loss = F.cross_entropy(scores[:len(ox)], torch.from_numpy(train_y[ox]))
            py = torch.from_numpy(pool_y)
            pool_loss = (F.cross_entropy(scores[len(ox):], py, reduction='none') * class_weights[py]).mean()
            loss = .25 * off_loss + .75 * pool_loss
            loss.backward()
            lr_end = optimizer.param_groups[0]['lr']
            optimizer.step()
            step += 1
            if scheduler is not None and step < total_steps:
                scheduler.step()
            lr_rows.append((step, epoch+1, lr_end))
            epoch_loss += loss.item()
            seen += len(py)
            if batch_number % 10 == 0 or seen == 120000:
                print(f'Epoch {epoch+1}, {seen}/120000 rows, loss {loss.item():.3f}', flush=True)
        assert seen == 120000 and batch_number == steps_per_epoch
        model.eval()
        with torch.no_grad():
            scores = model(csr(x), torch.from_numpy(probe_centers),
                           assign(x, probe_centers, (probe_centers ** 2).sum(1))).numpy()
        result = dict(metrics(y, scores), pool_rows=120000, epochs=epoch+1, device='cpu',
                      hidden=args.hidden, dropout=.2, lr=args.lr, schedule=args.schedule,
                      lr_start=lr_start, lr_end=lr_end, train_loss=epoch_loss/batch_number,
                      validation_loss=float(F.cross_entropy(torch.from_numpy(scores),
                                                           torch.tensor(y, dtype=torch.long))))
        result['batching'] = 'every minibatch draws from mixed source shards'
        out = OUT / args.name / f'epoch_{epoch+1}'
        out.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(lr_rows, columns=['step', 'epoch', 'lr']).to_csv(out.parent / 'lr_trace.csv', index=False)
        (out / 'metrics.json').write_text(json.dumps(result, indent=2))
        pred = scores.argmax(1)
        valid.assign(predicted_model=np.asarray(labels)[pred]).to_csv(out / 'predictions.csv', index=False)
        pd.DataFrame(confusion_matrix(y, pred), index=labels, columns=labels).to_csv(out / 'confusion.csv')
        np.savez(out / 'weights.npz', **{key: value.detach().numpy()
                                         for key, value in model.state_dict().items()})
        print(json.dumps(result), flush=True)
        model.train()



if __name__ == '__main__':
    main()
