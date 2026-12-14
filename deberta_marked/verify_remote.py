"""Run on the original Colab host, returning aggregate metrics only."""
from pathlib import Path
import json
import numpy as np
import pyarrow.parquet as pq
import torch
from safetensors import safe_open

d = Path('/content/marked_run')
val = pq.read_table('/content/official_val_540.parquet', columns=['model','id']).to_pydict()
settings = json.loads((d/'settings.json').read_text())
records = [json.loads(line) for line in (d/'metrics.jsonl').read_text().splitlines()]
assert (d/'done.json').exists() and 'DONE' in Path('/content/train.log').read_text()
assert 'ENCODED' in Path('/content/encode.log').read_text()
done = json.loads((d/'done.json').read_text())
plan=[(1,range(1250,6251,1250)),(2,[135,270,405])]
if settings.get('source')=='s1_05000':
    plan=[(1,[6250*e+j for e in range(settings['stages'][0][0]) for j in (1563,3125,4688,6250)])]
for stage, steps in plan:
    names = [f's{stage}_{i:05d}' for i in steps]
    scores = {}
    for name in names:
        rec = [r for r in records if r['name']==name][-1]
        with np.load(d/(name+'.npz')) as z:
            assert z['ids'].tolist()==val['id']
            assert z['classes'].tolist()==settings['labels']
            assert z['classes'][z['y']].tolist()==val['model']
            a = z['logits'].astype('float64')
            y = z['y']
            assert a.shape==(540,18) and np.isfinite(a).all()
            assert (np.bincount(y)==30).all()
            acc = (a.argmax(1)==y).mean()
            loss = (np.logaddexp.reduce(a,axis=1)-a[np.arange(len(a)),y]).mean()
            assert abs(acc-rec['balanced_accuracy'])<1e-6 and abs(loss-rec['loss'])<1e-5
            scores[name] = (rec['balanced_accuracy'],-rec['loss'])
    best = max(scores,key=scores.get)
    root = d/f'best_s{stage}'
    assert json.loads((root/'metrics.json').read_text())['name']==done[str(stage)][2]==best
    assert json.loads((root/'settings.json').read_text())==settings
    assert len(json.loads((root/'config.json').read_text())['id2label'])==18
    with safe_open(root/'model.safetensors',framework='pt') as f:
        assert f.get_tensor('classifier.weight').shape==(18,768)
        assert len(f.keys())>150
    marks = torch.load(root/'marks.pt',weights_only=True,map_location='cpu')
    for name in ['lex','shape']:
        assert torch.isfinite(marks[name]['weight']).all()
    print('verified',stage,len(scores),best,scores[best])
