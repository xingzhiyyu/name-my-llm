"""Run the full optimizer, checkpoint and quantized inference path in a temporary directory."""
import gc
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import torch
import train
import quant_check
from model import backbone


def random_weights(path, quant=False, **kw):
    return backbone(path, quant=quant, synthetic=True)


def subset(data, indices):
    xs, labels = train.unpack(data)
    return torch.cat([xs[i] for i in indices]), data[1][indices], labels[indices]


if __name__ == '__main__':
    parent = Path.cwd()
    with TemporaryDirectory(dir=parent) as tmp:
        os.chdir(tmp)
        Path('base').symlink_to(parent/'base', target_is_directory=True)
        d = torch.load(parent/'encoded.pt', weights_only=True)
        d['ext'] = subset(d['ext'], list(range(64)))
        d['official'] = subset(d['official'], list(range(16)))
        keep = [int((d['valid'][2] == i).nonzero()[0].item()) for i in range(18)]
        d['valid'] = subset(d['valid'], keep)
        d['ids'] = [d['ids'][i] for i in keep]
        torch.save(d, 'encoded.pt')
        train.backbone = quant_check.backbone = random_weights
        train.run(SimpleNamespace(tokens=2048, checkpointing=False))
        gc.collect()
        torch.cuda.empty_cache()
        quant_check.check(SimpleNamespace(synthetic=False, adapter='best_s2'))
        print('SYNTHETIC PIPELINE OK')
        os.chdir(parent)
