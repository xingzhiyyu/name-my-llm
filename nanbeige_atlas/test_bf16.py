"""Check routed gradients, label symmetry and token-budget splitting on a tiny GPU model."""
import os
os.environ.update(BASE_PRECISION='bf16', MICRO='16')
from unittest.mock import patch
from transformers import LlamaConfig, LlamaForCausalLM
import numpy as np
import torch
import train

def test():
    torch.manual_seed(52)
    base=LlamaForCausalLM(LlamaConfig(vocab_size=512,hidden_size=128,num_hidden_layers=2,
        intermediate_size=256,num_attention_heads=4,num_key_value_heads=2)).to('cuda',torch.bfloat16)
    with patch.object(train.AutoModelForCausalLM,'from_pretrained',return_value=base):
        net=train.Atlas().train()
    x=torch.randint(3,512,(2,64),device='cuda').repeat_interleave(2,0)
    n=torch.tensor([32,32,64,64],device='cuda')
    y=torch.tensor([0,1,0,1],device='cuda')
    l=net(x,n,y)
    assert torch.equal(l[0::2],l[1::2])
    l.mean().backward()
    for m in net.routes:
        assert m.b.grad[:2].abs().sum()>0 and m.b.grad[2:].abs().sum()==0
        assert m.base.weight.grad is None
    assert net.prefix.grad[:2].abs().sum()>0 and net.prefix.grad[2:].abs().sum()==0
    with torch.no_grad():
        net.routes[0].b[1].normal_(0,0.2)
        l2=net(x,n,y)
    assert torch.equal(l[0::2],l2[0::2]) and not torch.equal(l[1::2],l2[1::2])
    group=np.arange(16)
    for width in [32,156,277,384]:
        batches=list(train.microbatches({'n':np.full(16,width)},group))
        assert np.array_equal(np.concatenate(batches),group)
        assert max(map(len,batches))*(width+train.P)<=train.TOKEN_BUDGET
    print('BF16 routing, frozen base, gradients and token budget passed')
if __name__=='__main__':
    test()
