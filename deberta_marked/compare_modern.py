"""Send existing reference arrays over SSH. Read the plus2 prediction only in remote memory."""
from pathlib import Path
import subprocess,base64,json,io
import numpy as np
import pandas as pd

root=Path(__file__).resolve().parents[1]
art=root/'artifacts'
m=art/'modernbert_large'
run=m/'runs/20261212_mbert_large_200k'
old=art/'deberta_gpuhome/pool120k_results/extra_epoch'
val=pd.read_parquet(m/'official_val_540.parquet')
classes=sorted(val.model.unique())
ids=val.id.to_numpy()
y=np.array([classes.index(x) for x in val.model])
def align(z,index,names):
    assert len(index)==len(set(index))==540 and set(index)==set(ids)
    assert len(names)==18 and set(names)==set(classes)
    return z[np.ix_(pd.Index(index).get_indexer(ids), pd.Index(names).get_indexer(classes))]
a={}
for stage in [1,2]:
    z=np.load(run/f'stage{stage}/best/val_logits.npz')
    a['M'+str(stage)]=align(z['logits'],z['ids'],z['classes'])
cfg=json.loads((root/'kaggle_submission/deberta_pool120k_dataset/config.json').read_text())
df=pd.read_csv(old/'best_acc_predictions.csv',dtype=str)
a['old']=align(np.load(old/'best_acc_logits.npy'), df.id,[cfg['id2label'][str(i)] for i in range(18)])
assert [int((z.argmax(1)==y).sum()) for z in a.values()]==[315,323,275]
b=io.BytesIO()
np.savez_compressed(b,**a,ids=np.array(ids.tolist()),classes=classes,y=y)
remote=r'''
import base64,io,json,hashlib,urllib.request,urllib.error,numpy as np
def run():
    repo='omoom0/ntl-deberta-marked-200k-1213'
    for url in ['https://modelscope.cn/api/v1/models/'+repo+'/repo?Revision=master&FilePath=plus2%2Fs1_12500.npz','https://modelscope.cn/models/'+repo+'/resolve/master/plus2/s1_12500.npz']:
        try:
            req=urllib.request.Request(url,headers={'Authorization':'Bearer '+token})
            with urllib.request.urlopen(req,timeout=20) as resp:
                raw=resp.read(30000)
            if hashlib.sha256(raw).hexdigest()=='2ba681c2c7b14a6aa88a4b7e124cfc5989d213da1135c18ee4b0ed6dae22a028':break
            print('checksum mismatch',len(raw))
        except urllib.error.HTTPError as e:print('HTTP',e.code)
    else:raise RuntimeError('remote verification failed')
    ref=np.load(io.BytesIO(base64.b64decode(data)))
    new=np.load(io.BytesIO(raw))
    y=ref['y']
    def idx(k):
        src=new[k].tolist()
        assert len(src)==len(set(src))==len(ref[k]) and set(src)==set(ref[k])
        return [src.index(x) for x in ref[k]]
    i,j=idx('ids'),idx('classes')
    assert np.array_equal(new['classes'][new['y'][i]],ref['classes'][y])
    arrays={k:ref[k].astype(float) for k in ('M1','M2','old')}
    arrays['new']=new['logits'][np.ix_(i,j)].astype(float)
    assert (arrays['new'].argmax(1)==y).sum()==296
    corr=lambda x,y:round(float(np.corrcoef(x.flatten(),y.flatten())[0,1]),5)
    def soft(x):
        p=np.exp(x-x.max(1,keepdims=True))
        return p/p.sum(1,keepdims=True)
    def center(x):return x-x.mean(1,keepdims=True)
    for l,r in [('new','M2'),('old','M2'),('new','M1'),('old','M1'),('old','new')]:
        a,b=arrays[l],arrays[r]
        x,z=a.argmax(1),b.argmax(1)
        ok=x==y
        good=z==y
        p,q=soft(a),soft(b)
        blend=lambda s:int((s.argmax(1)==y).sum())
        ca,cb=center(a),center(b)
        mask=np.arange(18)[None,:]!=y[:,None]
        print(l,r,json.dumps(dict(logit=corr(a,b),centered=corr(ca,cb),prob=corr(p,q),
            wrong_classes=corr(ca[mask],cb[mask]),errors=corr(ok,good),
            same=int((x==z).sum()),same_wrong=int(((x==z)&~good).sum()),
            both=int((ok&good).sum()),left=int((ok&~good).sum()),right=int((~ok&good).sum()),
            neither=int((~ok&~good).sum()),equal_prob=blend(p+q),equal_logit=blend(a+b),
            equal_scale=blend(ca/ca.std()+cb/cb.std()))))
try:run()
except Exception as e:print('ERROR',type(e).__name__);raise SystemExit(1)
'''
if __name__=='__main__':
    token=next(x.split('=',1)[1].strip().strip('"\'') for x in (root/'.env').read_text().splitlines() if x.startswith('MODELSCOPE_API_TOKEN='))
    src='token='+repr(token)+'\ndata='+repr(base64.b64encode(b.getvalue()))+'\n'+remote
    p=subprocess.run(['ssh','-F',str(Path.home()/'.ssh/cindy.conf'),'-o','BatchMode=yes','win-gpu-5-2',r'D:\dl-env\Scripts\python.exe -'],input=src,text=True,capture_output=True,timeout=90)
    print(p.stdout.replace(token,'***')[:2000])
    if p.returncode:print('exit',p.returncode)
