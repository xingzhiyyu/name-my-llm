"""Validate training state without loading the frozen 8B backbone."""
from pathlib import Path
import argparse
import torch


def verify(path, expected_step=None):
    obj = torch.load(path, map_location='cpu', weights_only=True, mmap=True)
    assert obj['settings']['base'] == 'unsloth/Meta-Llama-3.1-8B'
    assert obj['settings']['depths'] == [5, 11, 16, 21, 27, 32]
    assert obj['settings']['seed'] == 42
    if expected_step is not None:
        assert obj['step'] == expected_step and obj['stage'] == 1
    params = obj['params']
    assert {'head.weight', 'head.gate.weight', 'head.mix', 'head.log_scale'} <= set(params)
    assert any('lora_B' in k for k in params)
    assert len(obj['optimizer']['state']) == len(params)
    assert obj['cpu'].numel() and obj['gpu'].numel()
    assert all(torch.isfinite(t).all() for t in params.values())
    print('Verified', path, 'stage', obj['stage'], 'step', obj['step'], 'tensors', len(params))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('path', type=Path)
    parser.add_argument('--step', type=int)
    args = parser.parse_args()
    verify(args.path, args.step)
