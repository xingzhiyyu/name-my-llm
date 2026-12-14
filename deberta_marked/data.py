import hashlib
import json
from pathlib import Path

import pyarrow.parquet as pq
import torch


def load(folder):
    report = json.loads((folder/'clean_200k_report.json').read_text())
    data = []
    for key, n in zip(['pool_200k','official_train_2159','official_val_540'], [200000,2159,540]):
        item = report['files'][key]
        path = folder/Path(item['path']).name
        assert hashlib.sha256(path.read_bytes()).hexdigest() == item['sha256']
        columns = ['id', 'text', 'model'] + (['prompt_id'] if n < 3000 else [])
        rows = pq.read_table(path, columns=columns).to_pylist()
        assert len(rows) == n
        data.append(rows)
    pool, train, val = data
    assert not {r['prompt_id'] for r in train} & {r['prompt_id'] for r in val}
    assert len({r['id'] for r in train+val}) == 2699
    texts = {r['text'].strip() for r in pool}
    assert len(texts) == len(pool) and texts.isdisjoint(r['text'].strip() for r in train+val)
    labels = sorted({r['model'] for r in train})
    assert len(labels) == 18 and all({r['model'] for r in rows} == set(labels) for rows in data)
    return pool, train, val, labels


def prepare():
    from marks import Marker,encode
    pool,train,val,labels=load(Path('.'))
    marker=Marker('base/spm.model')
    for key,rows in [('val',val),('train',train),('pool',pool)]:
        xs,y=encode(rows,marker,labels)
        tmp=Path(key+'.tmp')
        torch.save((torch.cat(xs),list(map(len,xs)),y,[r['id'] for r in rows] if key=='val' else [],labels),tmp)
        tmp.replace(key+'.pt')
    print('ENCODED')


def cached(key):
    x,lens,y,ids,labels=torch.load(key+'.pt',weights_only=True,map_location='cpu')
    return (x.split(lens),y),ids,labels


if __name__=='__main__':
    prepare()
