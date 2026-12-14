"""Validate INT8 weights + FP16 compute against reference embeddings or trained logits."""
import argparse
import gc
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from model import Classifier, backbone
from prepare import unpack
from train import metrics, predict


def check(args):
    data = torch.load('encoded.pt', map_location='cpu', weights_only=True)
    valid = unpack(data['valid'])
    out = Path('run')
    out.mkdir(exist_ok=True)
    dst = out / args.adapter if args.adapter else None
    if dst:
        meta = json.loads((dst/'metrics.json').read_text())
        ref = np.load(out/(meta['name']+'.npz'))
        assert list(ref['ids']) == data['ids'] and list(ref['classes']) == data['labels']
        baseline = torch.from_numpy(ref['logits'])
    else:
        valid = tuple(x[:24] for x in valid)
        torch.manual_seed(42)
        m = Classifier(backbone('base', synthetic=args.synthetic))
        baseline = predict(m, valid, 1024, data['pad'], features=True)
        del m
        gc.collect()
        torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    torch.manual_seed(42)
    model = Classifier(backbone('base', quant=True, synthetic=args.synthetic))
    if dst:
        model.restore(dst/'adapter.pt')
    torch.cuda.synchronize()
    alloc = torch.cuda.memory_allocated()/2**30
    start = time.monotonic()
    quant = predict(model, valid, 1024, data['pad'], quant=True, features=not dst)
    torch.cuda.synchronize()
    sim = F.cosine_similarity(quant, baseline)
    report = dict(gpu=torch.cuda.get_device_name(), synthetic=args.synthetic, checkpoint=args.adapter,
                  n=len(sim), model_GiB=alloc, peak_GiB=torch.cuda.max_memory_allocated()/2**30,
                  reserved_GiB=torch.cuda.max_memory_reserved()/2**30, seconds=time.monotonic()-start,
                  cosine_mean=sim.mean().item(), cosine_min=sim.min().item())
    if dst:
        report.update(bf16=metrics(baseline,valid[1]), int8=metrics(quant,valid[1]),
                      changed=(baseline.argmax(1)!=quant.argmax(1)).sum().item())
        np.savez_compressed(dst/'int8.npz', logits=quant.numpy(), ids=data['ids'],
                            classes=data['labels'], y=valid[1].numpy())
    print(json.dumps(report, indent=2))
    if not args.synthetic:
        ((dst or out)/'quant.json').write_text(json.dumps(report, indent=2))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--adapter', choices=['best_s1', 'best_s2'])
    p.add_argument('--synthetic', action='store_true')
    args = p.parse_args()
    assert not (args.adapter and args.synthetic)
    check(args)
