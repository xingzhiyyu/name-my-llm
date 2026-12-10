import numpy as np
import torch
from scipy import sparse
from gpu_linear import cuda_csr, logits, assign

torch.manual_seed(42)
x = sparse.csr_matrix(np.array([[1, 0, 2], [0, 3, 0]], dtype=np.float32))
t = cuda_csr(x)
c = torch.tensor([[.2, 0, .4], [0, .5, 0]], device='cuda')
w = torch.randn(3, 2, device='cuda', requires_grad=True)
b = torch.zeros(2, device='cuda', requires_grad=True)
ids = assign(t, c)
actual = logits(t, w, b, c, 1)
dense = torch.tensor(x.toarray(), device='cuda') - c[ids]
assert torch.allclose(actual, dense @ w + b, atol=1e-5)
actual.sum().backward()
assert torch.allclose(w.grad, dense.sum(0)[:, None].expand(3, 2), atol=1e-5)
print('CUDA sparse forward, centroid subtraction, and dense weight gradient verified.')
print(torch.cuda.get_device_name(0))
