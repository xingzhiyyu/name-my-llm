"""Verify saved Native Qwen3-Embedding-8B 8-depth checkpoint integrity."""
import json
import sys
from pathlib import Path
import torch

path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path('qwen_embed_depth_run/resume.pt')
ckpt = torch.load(path, map_location='cpu', weights_only=True)
s = ckpt['settings']
assert s['base'] == 'Qwen/Qwen3-Embedding-8B', s['base']
assert s['recipe'] == 'native_q8_multidepth_0679', s.get('recipe')
assert s['depths'] == [3, 6, 9, 12, 18, 24, 30, 36], s['depths']
assert s['pooling'] == 'last' and s['readout_width'] == 32768 and len(s['labels']) == 18
p = ckpt['params']
# 36 * 7 * 2 LoRA + 8 * 2 LayerNorm + 2 plain + 2 centered = 524
assert len(p) == 36 * 7 * 2 + 20, len(p)
assert all(torch.isfinite(t).all() for t in p.values())
head = {k: v for k, v in p.items() if k.startswith('head.')}
assert len(head) == 20, head.keys()
print('OK', path, 'stage', ckpt['stage'], 'step', ckpt['step'], 'quant', s.get('quant'),
      'best', json.dumps(ckpt['best']))
