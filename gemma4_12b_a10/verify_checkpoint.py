"""Validate local training state without loading the frozen 12B backbone."""
from pathlib import Path
import argparse
import torch


def verify(path, expected_step=None):
    obj = torch.load(path, map_location='cpu', weights_only=True, mmap=True)
    assert obj['settings']['base'] == 'google/gemma-4-12B'
    assert obj['settings']['quantization'] == 'nf4-double'
    assert len(set(obj['settings']['depths'])) == (6 if obj['settings']['mode']=='depth' else 1)
    assert obj['settings']['seed'] == 42
    if expected_step is not None:
        assert obj['step'] == expected_step and obj['stage'] == 1
    params = obj['params']
    if obj['settings']['mode']=='depth':
        assert {'head.weight','head.gate.weight','head.mix','head.log_scale'} <= set(params)
    assert any('lora_B' in k for k in params)
    assert len(obj['optimizer']['state']) == len(params)
    assert obj['cpu'].numel() and obj['gpu'].numel()
    assert all(torch.isfinite(t).all() for t in params.values())
    print('Verified',path, 'stage',obj['stage'],'step',obj['step'],'tensors',len(params))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('path', type=Path)
    parser.add_argument('--step',type=int)
    args = parser.parse_args()
    verify(args.path,args.step)
