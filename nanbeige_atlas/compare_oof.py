"""Compare the published Qwen3-4B Base ATLAS OOF and Nanbeige on identical IDs."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy.stats import binomtest
from prepare import verify

root=Path('artifacts/nanbeige_atlas')
pub=root/'wide'
verify(pub/'oof_all.parquet','59088858785c577abc4d8f4f0a007cc3576521ccb9bfd41c22797e6373236798')
verify(pub/'atlas_config.json','7fc2a48025875946756bac4936221ea05440b6a107b445db94a4540412f43adc')
cfg=json.loads((pub/'atlas_config.json').read_text())
frame=pd.read_parquet('gemma4_12b_a10/data/official_val_540.parquet')
labels=sorted(frame.model.unique())
a=pd.read_parquet(pub/'oof_all.parquet').set_index('id').loc[frame.id]
assert list(a.y.map(cfg['labels'].__getitem__))==list(frame.model)
q=a[['LL_'+k for k in labels]].to_numpy().argmax(1)
for run in [root/'remote_small',pub]:
    if not (run/'val_ll.npz').exists():
        continue
    v=np.load(run/'val_ll.npz')
    y=v['y']
    assert (v['ids']==frame.id).all() and (y==frame.model.map(labels.index)).all()
    ok1=q==y
    ok2=v['ll'].argmax(1)==y
    m=json.loads((run/'metrics.json').read_text())
    result=dict(n=len(y),qwen3_4b=int(ok1.sum()),nanbeige=int(ok2.sum()),both=int(sum(ok1&ok2)),
                qwen_only=int(sum(ok1&~ok2)),nanbeige_only=int(sum(~ok1&ok2)),
                exact_p=binomtest(sum(ok1&~ok2),sum(ok1!=ok2)).pvalue,
                rerank_exact_p=binomtest(m['lost'],m['lost']+m['fixed']).pvalue)
    print(run,result)
    (pub/(run.name+'_vs_qwen4b.json')).write_text(json.dumps(result,indent=2))
