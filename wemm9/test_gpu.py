"""Offline shape and gradient check. No learned weights or saved artifacts."""
import torch
from model import Classifier, backbone

torch.manual_seed(42)
model = Classifier(backbone('base', synthetic=True))
print('trainable', sum(p.numel() for p in model.adapter().values()))
for width in (128, 512):
    ids = torch.randint(0, 100000, (2048//width, width), device='cuda')
    mask = torch.ones_like(ids)
    mask[0, -18:] = 0
    model.zero_grad(set_to_none=True)
    with torch.autocast('cuda', dtype=torch.bfloat16):
        logits = model(ids, mask)
    torch.nn.functional.cross_entropy(logits, torch.arange(len(ids), device='cuda')).backward()
    train = [p for p in model.parameters() if p.requires_grad]
    assert all(p.grad is not None for p in train)
    norm = torch.nn.utils.clip_grad_norm_(train, 1, error_if_nonfinite=True)
    print('synthetic width', width, 'grad norm', norm.item(), 'peakGiB', torch.cuda.max_memory_allocated()/2**30)
