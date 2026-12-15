"""Offline, single-GPU, text-only INT8 WeMM inference. Requires model.py alongside this file."""
import argparse
import json
from pathlib import Path
import time

import torch
from model import Inputs, Classifier, backbone


@torch.inference_mode()
def infer(texts, base, adapter=None, tokens=1024):
    tok = Inputs(base)
    xs = list(tok.encode(texts))
    if not xs or tokens < 1024:
        raise ValueError('need at least one text and a token budget of at least 1024')
    torch.cuda.reset_peak_memory_stats()
    model = Classifier(backbone(base, quant=True)).eval()
    labels = None
    if adapter is not None:
        model.restore(Path(adapter)/'adapter.pt')
        labels = json.loads((Path(adapter)/'settings.json').read_text())['labels']
        assert len(labels) == 18
    order = sorted(range(len(xs)), key=lambda i: len(xs[i]), reverse=True)
    result = torch.empty(len(xs), 18 if labels else 4096)
    start = 0
    torch.cuda.synchronize()
    t = time.monotonic()
    while start < len(order):
        width = (len(xs[order[start]])+7)//8*8
        ix = order[start:start+min(32,tokens//width)]
        ids = torch.full((len(ix),width), tok.eos_token_id, dtype=torch.long)
        mask = torch.zeros_like(ids)
        for i, j in enumerate(ix):
            ids[i,:len(xs[j])] = xs[j]
            mask[i,:len(xs[j])] = 1
        result[ix] = model(ids.cuda(), mask.cuda(), features=labels is None).cpu()
        start += len(ix)
    if not result.isfinite().all():
        raise FloatingPointError('nonfinite INT8 WeMM outputs')
    print(json.dumps(dict(device=torch.cuda.get_device_name(), mode='logits' if labels else 'pooled_features',
                          shape=list(result.shape), seconds=time.monotonic()-t,
                          peak_GiB=torch.cuda.max_memory_allocated()/2**30,
                          reserved_GiB=torch.cuda.max_memory_reserved()/2**30)))
    return result, labels


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--base', required=True)
    parser.add_argument('--adapter')
    parser.add_argument('--parquet', required=True)
    parser.add_argument('--limit', type=int, default=24)
    args = parser.parse_args()
    import pyarrow.parquet as pq
    texts = pq.read_table(args.parquet, columns=['text']).column(0).slice(0,args.limit).to_pylist()
    infer(texts, args.base, args.adapter)
