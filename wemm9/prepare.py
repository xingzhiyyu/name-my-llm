import os
from pathlib import Path
import torch
from data import load
from model import Inputs

def prepare():
    tok = Inputs('base')
    pool, train, valid, labels = load(Path('data'))
    print('data verified', len(pool), len(train), len(valid), labels)
    result = {'labels': labels, 'pad': tok.eos_token_id, 'ids': [r['id'] for r in valid]}
    for name, rows in [('valid', valid), ('official', train), ('ext', pool)]:
        xs = []
        for i in range(0, len(rows), 512):
            xs.extend(tok.encode([r['text'] for r in rows[i:i+512]]))
        lens = torch.tensor([len(x) for x in xs])
        print(name, 'mean', lens.float().mean().item(), 'total', lens.sum().item(), 'max', lens.max().item())
        result[name] = (torch.cat(xs).int(), lens, torch.tensor([labels.index(r['model']) for r in rows]))
    torch.save(result, 'encoded.tmp')
    os.replace('encoded.tmp', 'encoded.pt')

def unpack(data):
    x, lens, y = data
    return x.split(lens.tolist()), y

if __name__ == '__main__':
    prepare()
