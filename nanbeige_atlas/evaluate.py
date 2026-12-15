"""Quick raw likelihood diagnostic, then calibrated top-two replay at epoch end."""
import json
import numpy as np
import pandas as pd

def evaluate(net,step,labels,score,read,full):
    val=read('val')
    frame=pd.read_parquet('official_val_540.parquet')
    with np.load('oof__q38r4__oof.npz') as z:
        logp=pd.DataFrame(z['lp'],index=z['ids'],columns=z['labels']).loc[frame.id,labels].to_numpy()
    assert np.isfinite(logp).all()
    a,b=np.argsort(-logp,axis=1,kind='stable')[:,:2].T
    ids=np.arange(len(a))
    y=val['y']
    gap=logp[ids,a]-logp[ids,b]
    valid=(y==a)|(y==b)
    if not full:
        sel=np.where(gap<1.75)[0]
        ll=score(net,val,np.repeat(sel,2),np.stack([a[sel],b[sel]],1).ravel()).reshape(-1,2)
        np.savez(f'quick_{step}.npz',sel=sel,ll=ll,a=a,b=b,y=y,gap=gap)
        use=valid[sel]
        pred=np.where(ll[:,0]>=ll[:,1],a[sel],b[sel])
        print('raw pair diagnostic',step,'eligible',len(sel),'truth in pair',use.sum(),
              'raw correct',int((pred==y[sel]).sum()),'baseline correct',int((a[sel]==y[sel]).sum()))
        return
    def matrix(d):
        n=len(d['n'])
        return score(net,d,np.repeat(np.arange(n),18),np.tile(np.arange(18),n)).reshape(n,18)
    ll=matrix(val)
    np.savez('val_ll.npz',ll=ll,y=y,n=val['n'],ids=frame.id.to_numpy(str))
    cal=read('cal')
    ref=matrix(cal)
    np.savez('cal_ll.npz',ll=ref,y=cal['y'],n=cal['n'])
    delta=np.zeros(len(y))
    for i,j in set(zip(a,b)):
        sel=(a==i)&(b==j)
        d=(ref[:,j]-ref[:,i])*np.sqrt(cal['n'])
        u,v=d[cal['y']==i],d[cal['y']==j]
        slope=(v.mean()-u.mean())/((u.var()+v.var())/2+1e-8)
        raw=(ll[sel,j]-ll[sel,i])*np.sqrt(val['n'][sel])
        delta[sel]=(raw-(u.mean()+v.mean())/2)*slope
    swap=(gap<1.75)&(.4*np.clip(delta,-8,8)>gap)
    pred=np.where(swap,b,a)
    result=dict(raw_accuracy=float((ll.argmax(1)==y).mean()),baseline=float((a==y).mean()),
                calibrated_replay=float((pred==y).mean()),changes=int(swap.sum()),
                fixed=int((swap&(b==y)).sum()),lost=int((swap&(a==y)).sum()))
    print(result)
    with open('metrics.json','w') as f:
        json.dump(result,f,indent=2)
