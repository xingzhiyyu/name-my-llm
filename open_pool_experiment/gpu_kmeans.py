"""Small exact sparse TF-IDF K-Means on CUDA, no low-rank projection."""
import numpy as np
import torch
from gpu_linear import cuda_csr


def kmeans(x, k, n_init=3, max_iter=60, seed=42):
    t = cuda_csr(x)
    xn = torch.as_tensor(np.asarray(x.multiply(x).sum(axis=1)).ravel(), device='cuda')
    best, best_inertia = None, float('inf')
    row_ids = torch.repeat_interleave(torch.arange(x.shape[0], device='cuda'), t.crow_indices()[1:] - t.crow_indices()[:-1])
    with torch.no_grad():
        for init in range(n_init):
            rng = np.random.default_rng(seed + init)
            centers = torch.as_tensor(x[rng.choice(x.shape[0], k, replace=False)].toarray(), device='cuda')
            previous = None
            for iteration in range(max_iter):
                distances = xn[:, None] + centers.square().sum(1)[None, :] - 2*torch.sparse.mm(t, centers.T.contiguous())
                labels = distances.argmin(1)
                if previous is not None and torch.equal(labels, previous):
                    break
                previous = labels.clone()
                sums = torch.zeros_like(centers)
                flat = labels[row_ids] * x.shape[1] + t.col_indices()
                sums.view(-1).scatter_add_(0, flat, t.values())
                counts = torch.bincount(labels, minlength=k)
                used = counts > 0
                centers[used] = sums[used] / counts[used, None]
                del sums, flat
            distances = xn[:, None] + centers.square().sum(1)[None, :] - 2*torch.sparse.mm(t, centers.T.contiguous())
            inertia = float(distances.min(1).values.sum())
            print(f'CUDA K-Means k={k}, init={init}, iterations={iteration+1}, inertia={inertia:.3f}', flush=True)
            if inertia < best_inertia:
                best, best_inertia = centers.cpu().numpy().copy(), inertia
    return best.astype(np.float32)
