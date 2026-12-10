"""Out-of-core global row shuffle, retaining all examples and original row IDs."""
import json
from pathlib import Path
import shutil
import sys
import numpy as np
from scipy import sparse

ROOT=Path(__file__).resolve().parent


def shuffle(stage):
    folder=ROOT/'cache'/stage
    if (folder/'shuffle_done.json').exists():
        return
    info=json.loads((folder/'ready.json').read_text())
    (folder/'unshuffled_ready.json').write_text(json.dumps(info,indent=2))
    rng=np.random.default_rng(42)
    tmp=folder/'shuffle_parts'; dest=folder/'shuffled'
    tmp.mkdir(exist_ok=True);dest.mkdir(exist_ok=True)
    offset=0
    for i,item in enumerate(info['shards']):
        x=sparse.load_npz(folder/item['path']);y=np.load(folder/item['y'])
        buckets=rng.integers(0,16,size=len(y));rows=np.arange(offset,offset+len(y));offset+=len(y)
        for b in np.unique(buckets):
            p=tmp/f'b{b:02d}';p.mkdir(exist_ok=True)
            mask=buckets==b
            sparse.save_npz(p/f'{i:04d}.npz',x[mask],compressed=False)
            np.savez(p/f'{i:04d}_meta.npz',y=y[mask],rows=rows[mask])
        if i%20==0:print(stage,'shuffle split',i,'/',len(info['shards']),flush=True)
    seen=np.zeros(info['pool_rows'],dtype=bool);counts=np.zeros(18,dtype=np.int64);shards=[];index=0
    for b in range(16):
        parts=sorted((tmp/f'b{b:02d}').glob('????.npz'))
        matrices=[sparse.load_npz(p) for p in parts]
        x=sparse.vstack(matrices,format='csr');del matrices
        metas=[np.load(p.with_name(p.stem+'_meta.npz')) for p in parts]
        y=np.concatenate([m['y'] for m in metas]);rows=np.concatenate([m['rows'] for m in metas])
        for m in metas:m.close()
        order=rng.permutation(len(y));x=x[order];y=y[order];rows=rows[order]
        assert not seen[rows].any();seen[rows]=True
        counts+=np.bincount(y,minlength=18)
        for start in range(0,len(y),2048):
            path=dest/f'pool_{index:04d}.npz';yp=dest/f'pool_{index:04d}_y.npy';rp=dest/f'pool_{index:04d}_rows.npy'
            sparse.save_npz(path,x[start:start+2048],compressed=False)
            np.save(yp,y[start:start+2048]);np.save(rp,rows[start:start+2048])
            shards.append({'path':str(path.relative_to(folder)),'y':str(yp.relative_to(folder)),
                           'row_ids':str(rp.relative_to(folder)),'rows':len(y[start:start+2048])})
            index+=1
        del x,y,rows,metas
        shutil.rmtree(tmp/f'b{b:02d}')
        print(stage,'shuffle bucket complete',b+1,'/16',flush=True)
    assert seen.all() and counts.tolist()==info['pool_counts']
    info['shards']=shards;info['global_shuffle']=True
    (folder/'ready.json').write_text(json.dumps(info,indent=2))
    (folder/'shuffle_done.json').write_text(json.dumps({'rows':int(seen.sum()),'counts_unchanged':True,'seed':42}))
    shutil.rmtree(tmp)
    print(stage,'GLOBAL SHUFFLE COMPLETE',seen.sum(),flush=True)


if __name__=='__main__':
    shuffle(sys.argv[1])
