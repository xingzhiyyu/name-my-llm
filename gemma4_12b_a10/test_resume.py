"""CPU integration check on a tiny real NF4 Gemma, without downloading weights."""
import tempfile
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import torch
from transformers import Gemma4UnifiedConfig, Gemma4UnifiedForConditionalGeneration
import train
from model import build_model
from test_model import tiny


def main():
    torch.set_num_threads(1)
    rows = [dict(id=str(i)) for i in range(641)]
    def encode(batch, *args):
        return [torch.tensor([3,4,i%18+5]) for i in range(len(batch))], torch.arange(len(batch))%18
    example = (rows, rows[:18], rows[:18], list(map(str,range(18))))
    with tempfile.TemporaryDirectory() as root, patch.object(train, 'load',return_value=example), \
            patch.object(train, 'encode',encode), patch.object(train.AutoTokenizer, 'from_pretrained',
            return_value=SimpleNamespace(pad_token_id=0)):
        base = Path(root)/'base'
        out = Path(root)/'out'
        Gemma4UnifiedForConditionalGeneration(Gemma4UnifiedConfig(text_config=tiny().config)).save_pretrained(base)
        args = SimpleNamespace(out=out,base=str(base),data='.',mode='depth',tokens=1024,
                               microbatch=32,benchmark=True)
        train.run(args,device='cpu')
        snap = torch.load(out/'resume.pt', map_location='cpu',weights_only=True)
        assert snap['step']==20 and (out/'benchmark.json').exists()
        assert any(p.abs().sum()>0 for k,p in snap['params'].items() if 'lora_B' in k)
        args.benchmark=False
        train.run(args,device='cpu')
        assert len(json.loads((out/'done.json').read_text()))==2
        for stage in (1,2):
            model=build_model(base,adapter=out/f'best_s{stage}',device='cpu')
            x=torch.tensor([[3,4,5]])
            with torch.no_grad(), torch.autocast('cpu',dtype=torch.bfloat16):
                assert model(x,torch.ones_like(x)).isfinite().all()
        print('NF4 benchmark, resume, both training stages and adapter reload OK')


if __name__=='__main__':
    main()
