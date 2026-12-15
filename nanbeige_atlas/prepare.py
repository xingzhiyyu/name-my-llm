"""Run in the experiment directory on the GPU host."""
from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd
from tokenizers import Tokenizer

def verify(path, digest):
    with open(path, 'rb') as f:
        assert hashlib.file_digest(f,'sha256').hexdigest() == digest, path

def main():
    for meta in json.load(open('clean_200k_report.json'))['files'].values():
        f = Path(meta['path'])
        if not f.exists():
            parts = sorted(Path('.').glob(f.name+'.[0-9]*'),key=lambda p:int(p.suffix[1:]))
            with open(f.name+'.tmp','wb') as out:
                for p in parts:
                    out.write(p.read_bytes())
            verify(f.name+'.tmp', meta['sha256'])
            Path(f.name+'.tmp').replace(f)
            for p in parts:
                p.unlink()
        verify(f,meta['sha256'])
    pool = pd.read_parquet('open_pool_clean_200k.parquet',columns=['text','model'])
    val = pd.read_parquet('official_val_540.parquet')
    cal = pd.read_parquet('official_train_2159.parquet')
    labels=sorted(pool.model.unique())
    assert len(labels)==18 and len(pool)==200000 and len(val)==540
    assert set(labels)==set(val.model)==set(cal.model)
    assert not set(pool.text).intersection(set(val.text)|set(cal.text))
    assert not set(val.id).intersection(cal.id)
    json.dump(labels,open('labels.json','w'))
    tok=Tokenizer.from_file('base/tokenizer.json')
    for name,frame in [('val',val),('cal',cal),('pool',pool)]:
        ids=np.zeros((len(frame),384),dtype=np.int32)
        lengths=[]
        for start in range(0,len(frame),2048):
            for i,row in enumerate(tok.encode_batch(frame.text.iloc[start:start+2048].tolist(),add_special_tokens=False),start):
                seq=row.ids[:383]+[2]
                ids[i,:len(seq)]=seq
                lengths.append(len(seq))
        np.savez(name+'.npz',x=ids,n=np.array(lengths),y=np.array([labels.index(s) for s in frame.model]))
        print(name,len(frame),np.mean(lengths),np.bincount(np.array([labels.index(s) for s in frame.model])),flush=True)
if __name__=='__main__':
    main()
