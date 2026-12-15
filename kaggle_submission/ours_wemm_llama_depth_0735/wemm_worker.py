"""WeMM text grouping from the frozen base, then author scores from the S2 adapter."""
import argparse
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F
from wemm_model import Inputs, Classifier, backbone


@torch.inference_mode()
def predict(model, xs, pad, grouping, budget=1024):
    order = sorted(range(len(xs)), key=lambda i: len(xs[i]), reverse=True)
    result = torch.empty((len(xs), 4096 if grouping else 18), dtype=torch.float32)
    pos = 0
    while pos < len(xs):
        width = (len(xs[order[pos]]) + 7) // 8 * 8
        ix = order[pos:pos+min(32, max(1, budget//width))]
        ids = torch.full((len(ix), width), pad, dtype=torch.long)
        mask = torch.zeros_like(ids)
        for j, i in enumerate(ix):
            ids[j, :len(xs[i])] = xs[i]
            mask[j, :len(xs[i])] = 1
        try:
            ids, mask = ids.cuda(), mask.cuda()
            if grouping:
                hidden = model.encoder(input_ids=ids, attention_mask=mask, use_cache=False).last_hidden_state
                out = F.normalize(hidden[torch.arange(len(ix),device=ids.device),mask.sum(1)-1].float())
                del hidden
            else:
                out = model(ids,mask)
            result[ix] = out.float().cpu()
            del out
        except torch.cuda.OutOfMemoryError:
            if len(ix) == 1:
                raise
            budget = max(width, budget//2)
            del ids, mask
            torch.cuda.empty_cache()
            continue
        pos += len(ix)
    assert torch.isfinite(result).all()
    return result.numpy()


def main():
    p = argparse.ArgumentParser()
    for key in ('base','adapter','data','out'):
        p.add_argument('--'+key, required=True, type=Path)
    p.add_argument('--preview', action='store_true')
    args = p.parse_args()
    start = time.monotonic()
    cfg = json.loads((args.adapter/'settings.json').read_text())
    assert cfg['base']=='tencent/WeMM-Embedding-9B' and len(set(cfg['labels']))==18
    test = pd.read_csv(args.data/'test.csv',dtype={'id':str})
    train = pd.read_csv(args.data/'train.csv',usecols=['text'])
    tok = Inputs(args.base)
    xs = list(tok.encode(test.text.fillna('').tolist()))
    train_xs = list(tok.encode(train.text.fillna('').tolist()))
    print('WeMM GPU',torch.cuda.get_device_name(), 'rows', len(xs), 'reference',len(train_xs), flush=True)
    model = Classifier(backbone(args.base,quant=True)).eval()
    # The B projections are still zero here. Grab the unadapted <embedding> token.
    vectors = predict(model, xs+train_xs, tok.eos_token_id, True)
    assert np.allclose(np.linalg.norm(vectors,axis=1),1,atol=1e-4)
    model.restore(args.adapter/'adapter.pt')
    logits = predict(model, xs, tok.eos_token_id, False)
    assert logits.shape==(len(xs),18) and logits.std()>.1
    np.savez(args.out, ids=test.id.to_numpy(dtype=str), labels=np.asarray(cfg['labels']),
             query=vectors[:len(xs)], reference=vectors[len(xs):], logits=logits)
    print('WEMM_INT8_OK',logits.shape,'peakGiB',round(torch.cuda.max_memory_allocated()/2**30,3),
          'seconds',round(time.monotonic()-start,1),flush=True)


if __name__=='__main__':
    main()
