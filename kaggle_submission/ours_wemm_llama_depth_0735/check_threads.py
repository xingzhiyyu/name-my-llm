"""Reproduce the dual-worker call on CPU with a tiny ModernBERT, using generated worker code."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json
import textwrap

import numpy as np
import torch
from transformers import ModernBertConfig, ModernBertForSequenceClassification

HERE = Path(__file__).resolve().parent
torch.manual_seed(0)
torch.set_num_threads(1)

@torch.inference_mode()
def run(source, n):
    begin = source.index('    def _worker(slot):')
    prefix = '    @torch.inference_mode()\n'
    if source[:begin].endswith(prefix):
        begin -= len(prefix)
    body = textwrap.dedent(source[begin:source.index('    del models',begin)])
    config=ModernBertConfig(vocab_size=64,hidden_size=32,intermediate_size=64,num_hidden_layers=2,
                            num_attention_heads=4,pad_token_id=0,sep_token_id=2,bos_token_id=1,
                            eos_token_id=2,cls_token_id=1,num_labels=18,local_attention=8,
                            max_position_embeddings=64,reference_compile=False,attn_implementation='eager')
    models=[ModernBertForSequenceClassification(config).eval() for _ in range(2)]
    def pad(seqs,pad_id,dev):
        ids=torch.tensor(seqs)
        return ids,torch.ones_like(ids)
    result=np.full((n,18),np.nan)
    env=dict(torch=torch,models=models,logits=result,log=print,pad_id=0,
             _pad_batch=pad,use_gpus=[0,1] if n>=64 else [0],
             ThreadPoolExecutor=ThreadPoolExecutor,encoded=[[1,4,5,2]]*n,
             batches=[np.arange(i,min(n,i+16)) for i in range(0,n,16)])
    exec(body,env)
    assert np.isfinite(result).all()

if __name__=='__main__':
    cells=json.loads((HERE/'wemm_dual_depth.ipynb').read_text())['cells']
    latest=next(s for s in (''.join(c['source']) for c in cells) if s.startswith('%%writefile ours_runners.py'))
    original=HERE/'preview-v1/ours_runners.py'
    if original.exists():
        run(original.read_text(),3)
        try:
            run(original.read_text(),128)
        except RuntimeError as error:
            print('Original worker failed:',error)
            assert 'requires grad' in str(error) or 'Inference tensors' in str(error)
        else:
            raise AssertionError('Did not reproduce the old thread failure')
    for size in (3,63,64,128):
        run(latest,size)
    print('ModernBERT worker regression passed')
