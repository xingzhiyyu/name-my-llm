"""Memory-bounded CUDA linear TF-IDF models, with optional centroid subtraction."""
import gc
import json
import math
from pathlib import Path
import time

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from scipy import sparse
from sklearn.metrics import accuracy_score, balanced_accuracy_score, classification_report, confusion_matrix, f1_score

ROOT = Path(__file__).resolve().parent
DEVICE = 'cuda'


def cuda_csr(x):
    x = x.tocsr().astype(np.float32, copy=False)
    return torch.sparse_csr_tensor(torch.as_tensor(x.indptr, dtype=torch.int64, device=DEVICE),
                                   torch.as_tensor(x.indices, dtype=torch.int64, device=DEVICE),
                                   torch.as_tensor(x.data, device=DEVICE), size=x.shape, device=DEVICE)


def assign(x, centers):
    dot = torch.sparse.mm(x, centers.T.contiguous())
    cn = centers.square().sum(1)
    ids = (cn[None, :] - 2 * dot).argmin(1)
    return ids


class Store:
    def __init__(self, name):
        self.root = ROOT / 'cache' / name
        self.info = json.loads((self.root / 'ready.json').read_text())
        self.labels = self.info['labels']
        self.x = sparse.load_npz(self.root / 'official.npz')
        self.y = np.load(self.root / 'official_y.npy')
        self.probe = sparse.load_npz(self.root / 'probe.npz')
        self.probe_y = np.load(self.root / 'probe_y.npy')
        self.original_centers = torch.as_tensor(np.load(self.root / 'official_centers.npy'), device=DEVICE)
        self.probe_centers = torch.as_tensor(np.load(self.root / 'probe_centers.npy'), device=DEVICE)

    def pool_batches(self, seed=42, batch_size=1024, shuffle=True):
        rng = np.random.default_rng(seed)
        shards = self.info['shards']
        order = rng.permutation(len(shards)) if shuffle else range(len(shards))
        # Mix multiple shards before batching; source files can be label-sorted.
        # A single label-heavy shard makes Adam chase the most recent class.
        mix = (len(shards) if len(shards) <= 9 else 8) if shuffle else 1
        for group_start in range(0, len(shards), mix):
            group = order[group_start:group_start+mix]
            matrices = [sparse.load_npz(self.root / shards[index]['path']) for index in group]
            ys = [np.load(self.root / shards[index]['y']) for index in group]
            x = sparse.vstack(matrices, format='csr') if len(matrices) > 1 else matrices[0]
            y = np.concatenate(ys)
            del matrices, ys
            indices = rng.permutation(len(y)) if shuffle else np.arange(len(y))
            for start in range(0, len(y), batch_size):
                rows = indices[start:start+batch_size]
                yield x[rows], y[rows]
            del x, y

    def expanded_centers(self, iterations=2):
        file = self.root / 'expanded_centers.npy'
        if file.exists():
            return torch.as_tensor(np.load(file), device=DEVICE)
        centers = self.original_centers.clone()
        started = time.time()
        for iteration in range(iterations):
            sums = torch.zeros_like(centers)
            counts = torch.zeros(len(centers), device=DEVICE)
            batches = [(self.x, self.y)]
            import itertools
            stream = itertools.chain(batches, self.pool_batches(shuffle=False))
            total = 0
            with torch.no_grad():
                for x, _ in stream:
                    t = cuda_csr(x)
                    ids = assign(t, centers)
                    row_ids = torch.repeat_interleave(torch.arange(x.shape[0], device=DEVICE),
                                                       t.crow_indices()[1:] - t.crow_indices()[:-1])
                    flat = ids[row_ids] * x.shape[1] + t.col_indices()
                    sums.view(-1).scatter_add_(0, flat, t.values())
                    counts.scatter_add_(0, ids, torch.ones(len(ids), device=DEVICE))
                    total += x.shape[0]
                    del t, row_ids, flat, ids
                    if total % 20480 < 1024:
                        print(f'cluster pass {iteration+1}: {total} rows, {time.time()-started:.0f}s', flush=True)
            used = counts > 0
            centers[used] = sums[used] / counts[used, None]
            del sums, counts
            print(f'cluster pass {iteration+1} complete ({total} rows)', flush=True)
        np.save(file, centers.cpu().numpy())
        return centers


def logits(t, w, bias, centers, alpha):
    result = torch.sparse.mm(t, w)
    if alpha:
        result = result - alpha * (centers @ w)[assign(t, centers)]
    return result + bias


def predict(x, w, bias, centers, alpha, batch_size=512):
    result = []
    with torch.no_grad():
        for start in range(0, x.shape[0], batch_size):
            result.append(logits(cuda_csr(x[start:start+batch_size]), w, bias, centers, alpha).cpu().numpy())
    return np.vstack(result)


def metrics(y, scores):
    pred = scores.argmax(1)
    return {'accuracy': accuracy_score(y, pred), 'balanced_accuracy': balanced_accuracy_score(y, pred),
            'macro_f1': f1_score(y, pred, average='macro'), 'correct': int(sum(pred == y))}


def fit(store, alpha, reg, pool_weight, steps=250, seed=42, report_every=100):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    w = torch.zeros((store.x.shape[1], len(store.labels)), device=DEVICE, requires_grad=True)
    bias = torch.zeros(len(store.labels), device=DEVICE, requires_grad=True)
    opt = torch.optim.Adam([w, bias], lr=.03)
    centers = store.expanded_centers() if pool_weight else store.original_centers
    pool_counts = np.array(store.info['pool_counts'])
    class_weights = torch.as_tensor(pool_counts.sum() / (len(pool_counts) * pool_counts), dtype=torch.float32, device=DEVICE)
    started = time.time()
    stream = iter(store.pool_batches(seed)) if pool_weight else None
    epoch = 0
    for step in range(steps):
        indices = rng.integers(0, len(store.y), size=512)
        tx = cuda_csr(store.x[indices])
        ty = torch.as_tensor(store.y[indices], device=DEVICE)
        opt.zero_grad(set_to_none=True)
        off_loss = F.cross_entropy(logits(tx, w, bias, centers, alpha), ty)
        loss = (1 - pool_weight) * off_loss
        if pool_weight:
            try:
                bx, by = next(stream)
            except StopIteration:
                epoch += 1
                stream = iter(store.pool_batches(seed + epoch))
                bx, by = next(stream)
            tp = cuda_csr(bx)
            yp = torch.as_tensor(by, device=DEVICE)
            per_row = F.cross_entropy(logits(tp, w, bias, centers, alpha), yp, reduction='none')
            loss = loss + pool_weight * (per_row * class_weights[yp]).mean()
        loss = loss + .5 * reg * w.square().sum()
        loss.backward()
        opt.step()
        if (step + 1) % report_every == 0 or step + 1 == steps:
            print(f'fit alpha={alpha} reg={reg} pool={pool_weight}: {step+1}/{steps}, '
                  f'loss={float(loss.detach()):.4f}, {time.time()-started:.0f}s', flush=True)
    w, bias = w.detach(), bias.detach()
    probe_scores = predict(store.probe, w, bias, store.probe_centers, alpha)
    return w, bias, probe_scores, metrics(store.probe_y, probe_scores)


def save_result(name, store, config, w, bias, scores, result):
    out = ROOT / 'results' / name
    out.mkdir(parents=True, exist_ok=True)
    np.savez(out / 'weights.npz', w=w.cpu().numpy(), bias=bias.cpu().numpy())
    np.save(out / 'validation_logits.npy', scores)
    frame = pd.read_csv(store.root / 'probe.csv')
    frame['predicted_model'] = np.array(store.labels)[scores.argmax(1)]
    frame.to_csv(out / 'predictions.csv', index=False)
    labels = np.arange(len(store.labels))
    pd.DataFrame(classification_report(store.probe_y, scores.argmax(1), labels=labels,
                                      target_names=store.labels, output_dict=True, zero_division=0)).T.to_csv(out / 'classification_report.csv')
    pd.DataFrame(confusion_matrix(store.probe_y, scores.argmax(1), labels=labels),
                 index=store.labels, columns=store.labels).to_csv(out / 'confusion.csv')
    result = {**result, 'name': name, 'config': config, 'host': __import__('platform').node(),
              'python': __import__('sys').executable, 'device': DEVICE,
              'gpu': torch.cuda.get_device_name(0), 'official_train': store.info['official_rows'],
              'external_train': store.info['pool_rows'] if config['pool_weight'] else 0,
              'tfidf_fit': store.info['tfidf_fit'],
              'inference': 'unlabeled evaluation batch clusters separately; no prompt IDs as features'}
    (out / 'metrics.json').write_text(json.dumps(result, indent=2))
    print('RESULT', json.dumps(result), flush=True)


def main():
    if not torch.cuda.is_available():
        raise RuntimeError('This experiment must run on the specified remote CUDA device')
    torch.set_num_threads(4)
    print(json.dumps({'host': __import__('platform').node(), 'gpu': torch.cuda.get_device_name(0),
                      'cuda': torch.version.cuda, 'torch': torch.__version__}), flush=True)
    out = ROOT / 'results'
    out.mkdir(exist_ok=True)
    selection_file = out / 'selected_configs.json'
    if not selection_file.exists():
        dev = Store('dev')
        rows = []
        selected = {}
        for augmented in [False, True]:
            for alpha in [0.0, 1.0]:
                candidates = []
                for reg in [3e-5, 1e-4]:
                    for pool_weight in ([.25, .5, .75] if augmented else [0.0]):
                        w, bias, scores, result = fit(dev, alpha, reg, pool_weight, steps=250)
                        row = {'alpha': alpha, 'reg': reg, 'pool_weight': pool_weight, **result}
                        rows.append(row)
                        candidates.append(row)
                        pd.DataFrame(rows).to_csv(out / 'development_sweep.csv', index=False)
                        print('DEV', json.dumps(row), flush=True)
                        del w, bias, scores
                        gc.collect()
                name = ('augmented' if augmented else 'official') + ('_centered' if alpha else '_plain')
                selected[name] = max(candidates, key=lambda r: (r['balanced_accuracy'], r['macro_f1']))
        selection_file.write_text(json.dumps(selected, indent=2))
        del dev
        gc.collect()
        torch.cuda.empty_cache()
    else:
        selected = json.loads(selection_file.read_text())
    if '--dev-only' in __import__('sys').argv:
        print('DEVELOPMENT SELECTION COMPLETE', flush=True)
        return
    winner = max((k for k in selected if k.startswith('augmented')), key=lambda k: selected[k]['balanced_accuracy'])
    (out / 'predeclared_winner.json').write_text(json.dumps({'name': winner, 'rule': 'development balanced accuracy only'}))
    final = Store('final')
    summary = []
    for name, config in selected.items():
        file = out / name / 'metrics.json'
        if file.exists():
            summary.append(json.loads(file.read_text()))
            continue
        steps = max(400, 8 * math.ceil(final.info['pool_rows'] / 1024)) if config['pool_weight'] else 400
        w, bias, scores, result = fit(final, config['alpha'], config['reg'], config['pool_weight'], steps=steps)
        save_result(name, final, {**config, 'steps': steps, 'learning_rate': .03,
                                 'optimizer': 'Adam', 'objective': 'source-mixed class-balanced cross entropy + .5*reg*||W||^2'}, w, bias, scores, result)
        summary.append(json.loads(file.read_text()))
        del w, bias, scores
        gc.collect()
    pd.DataFrame([{k: v for k, v in row.items() if k not in ['config']} for row in summary]).to_csv(out / 'comparison.csv', index=False)
    print('ALL EXPERIMENTS COMPLETE', flush=True)


if __name__ == '__main__':
    from filelock import FileLock
    with FileLock(str(ROOT / 'training.lock')):
        main()
