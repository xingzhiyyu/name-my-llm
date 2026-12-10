"""Train a centered TF-IDF MLP using the same remote 120k sweep subset."""
import json
import math

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import confusion_matrix
from torch import nn
from torch.nn import functional as F

from gpu_linear import ROOT, assign, cuda_csr, metrics
from sweep import BATCH_SIZE, SweepStore


class CenteredMLP(nn.Module):
    def __init__(self, width, classes, hidden=128):
        super().__init__()
        self.input = nn.Linear(width, hidden)
        self.output = nn.Linear(hidden, classes)
        self.dropout = nn.Dropout(.2)

    def forward(self, features, centers, assignments):
        weights = self.input.weight.T.contiguous()
        hidden = torch.sparse.mm(features, weights)
        hidden = hidden - (centers @ weights)[assignments] + self.input.bias
        return self.output(self.dropout(F.relu(hidden)))


def main():
    if not torch.cuda.is_available():
        raise RuntimeError('Run full training on the remote CUDA machine.')
    torch.manual_seed(42)
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    winner = json.loads((ROOT / 'strength_size_sweep/selected.json').read_text())
    assert winner['pool_rows'] == 120000 and winner['strength'] == 1
    store = SweepStore('final')
    store.set_size(winner['pool_rows'])
    centers = store.expanded_centers()
    model = CenteredMLP(store.x.shape[1], len(store.labels)).cuda()
    optimizer = torch.optim.AdamW(model.parameters(), lr=.003, weight_decay=.01)
    rng = np.random.default_rng(42)
    counts = np.asarray(store.info['pool_counts'])
    class_weights = torch.as_tensor(counts.sum() / (len(counts) * counts),
                                    device='cuda', dtype=torch.float32)
    steps = math.ceil(winner['pool_rows'] / BATCH_SIZE)
    for step, (pool_x, pool_y) in enumerate(store.pool_batches(), start=1):
        indices = rng.integers(0, len(store.y), size=512)
        official = cuda_csr(store.x[indices])
        pool = cuda_csr(pool_x)
        official_y = torch.as_tensor(store.y[indices], device='cuda')
        pool_y = torch.as_tensor(pool_y, device='cuda')
        optimizer.zero_grad(set_to_none=True)
        official_loss = F.cross_entropy(model(official, centers, assign(official, centers)), official_y)
        pool_loss = F.cross_entropy(model(pool, centers, assign(pool, centers)), pool_y, reduction='none')
        loss = .25 * official_loss + .75 * (pool_loss * class_weights[pool_y]).mean()
        loss.backward()
        optimizer.step()
        if step % 10 == 0 or step == steps:
            print(f'{step}/{steps} loss={loss.item():.4f}', flush=True)
    assert step == steps
    model.eval()
    with torch.no_grad():
        probe = cuda_csr(store.probe)
        scores = model(probe, store.probe_centers, assign(probe, store.probe_centers)).cpu().numpy()
    out = ROOT / 'results' / 'mlp_120k'
    out.mkdir(parents=True, exist_ok=True)
    prediction = scores.argmax(1)
    pd.read_csv(store.root / 'probe.csv').assign(
        predicted_model=np.asarray(store.labels)[prediction]
    ).to_csv(out / 'predictions.csv', index=False)
    pd.DataFrame(confusion_matrix(store.probe_y, prediction, labels=np.arange(len(store.labels))),
                 index=store.labels, columns=store.labels).to_csv(out / 'confusion.csv')
    np.savez(out / 'weights.npz', **{name: value.detach().cpu().numpy()
                                     for name, value in model.state_dict().items()})
    result = dict(metrics(store.probe_y, scores), pool_rows=120000, steps=steps,
                  hidden=128, dropout=.2, lr=.003, weight_decay=.01,
                  gpu=torch.cuda.get_device_name())
    (out / 'metrics.json').write_text(json.dumps(result, indent=2))
    print(json.dumps(result), flush=True)


if __name__ == '__main__':
    main()
