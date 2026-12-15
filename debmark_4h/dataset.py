"""Mark text and build bounded lexical neighborhoods separately within each split."""
import json, os, time
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq
import torch
from sklearn.feature_extraction.text import TfidfVectorizer
from marks import Marker
from fetch import digest

FILES=['open_pool_clean_200k.parquet','official_train_2159.parquet','official_val_540.parquet']
CAP=6
def validate():
    hashes=json.loads(Path('data/files.json').read_text())
    for name,n in zip(FILES,(200000,2159,540)):
        p=Path('data')/name
        assert digest(p)==hashes[name] and pq.ParquetFile(p).metadata.num_rows==n
    tr,va=[pq.read_table(Path('data')/name,columns=['prompt_id','model']) for name in FILES[1:]]
    assert set(tr['prompt_id'].to_pylist()).isdisjoint(va['prompt_id'].to_pylist())
    labels=sorted(set(tr['model'].to_pylist()))
    assert len(labels)==18 and set(labels)==set(va['model'].to_pylist())
    print('Data verified: 200000 / 2159 / 540, prompt-disjoint official split')
    return labels

def groups(texts):
    # Sparse inverted index. Exclude common terms to bound work on the 200k split.
    n=len(texts)
    if n<2:return [[0]] if n else []
    tf=TfidfVectorizer(sublinear_tf=True,strip_accents='unicode',min_df=2,
                       max_df=min(96,max(2,round(n*.10))),dtype=np.float32)
    try: x=tf.fit_transform(texts)
    except ValueError:return [[j] for j in range(n)]
    xt=x.T.tocsr()
    edges=[]
    for start in range(0,n,512):
        sim=(x[start:start+512]@xt).tocsr()
        for j in range(sim.shape[0]):
            a,b=sim.indptr[j:j+2]
            idx=sim.indices[a:b];v=sim.data[a:b]
            keep=np.flatnonzero((idx!=start+j)&(v>=.18))
            if len(keep)>8:keep=keep[np.argpartition(-v[keep],7)[:8]]
            edges.extend((float(v[k]),start+j,int(idx[k])) for k in keep)
    owner=list(range(n))
    sets={i:[i] for i in range(n)}
    for _,a,b in sorted(edges,reverse=True):
        a,b=owner[a],owner[b]
        if a==b or len(sets[a])+len(sets[b])>CAP:continue
        # Avoid joining two long chains using only one weak bridge.
        if min(len(sets[a]),len(sets[b]))>1:continue
        for idx in sets.pop(b):
            owner[idx]=a
            sets[a].append(idx)
    return list(sets.values())

def encode(texts):
    marker=Marker('base/spm.model')
    chunks=[];lens=[];buf=[]
    for j,t in enumerate(texts,1):
        values,_=marker.encode(t)
        lens.append(len(values))
        buf.extend(values)
        if j%1024==0:
            chunks.append(torch.tensor(buf,dtype=torch.int32))
            buf=[]
        if j%20000==0:print('Encoded',j,'/',len(texts),flush=True)
    if buf:chunks.append(torch.tensor(buf,dtype=torch.int32))
    return torch.cat(chunks),lens

def get(split,labels,limit=0):
    path=Path('data')/FILES[split]
    cache=Path('cache')/(path.stem+f'-{limit}.pt')
    cache.parent.mkdir(exist_ok=True)
    key=''.join(digest(Path(p)) for p in ['dataset.py','marks.py','base/spm.model','data/files.json'])
    if cache.exists():
        obj=torch.load(cache,map_location='cpu',weights_only=True)
        if obj['key']!=key:obj=None
    else:obj=None
    if obj is None:
        table=pq.read_table(path,columns=['id','text','model'])
        if limit: table=table.slice(0,limit)
        texts=table['text'].to_pylist()
        y=torch.tensor([labels.index(v) for v in table['model'].to_pylist()])
        if not limit: assert len(y.unique())==len(labels)
        print('Clustering',path.name,len(texts),flush=True)
        g=groups(texts)
        flat,lens=encode(texts)
        obj=dict(key=key,flat=flat,lens=lens,groups=g,y=y,ids=table['id'].to_pylist())
        tmp=cache.with_suffix('.tmp')
        torch.save(obj,tmp)
        os.replace(tmp,cache)
    n=len(obj['lens'])
    assert sorted(i for g in obj['groups'] for i in g)==list(range(n))
    nrel=sum(len(g) for g in obj['groups'] if len(g)>1)
    print(path.name,'rows',n,'grouped',nrel,'groups',len(obj['groups']),flush=True)
    obj['xs']=obj.pop('flat').split(obj['lens'])
    return obj
