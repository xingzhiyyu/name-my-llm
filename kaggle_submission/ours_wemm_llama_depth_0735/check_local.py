"""Offline integration checks for both command paths and three-model holdout proxy."""
import json
import os
from pathlib import Path
import sys
import types
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from scipy.special import softmax

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
cells = [''.join(c['source']) for c in json.loads((HERE/'wemm_dual_depth.ipynb').read_text())['cells']]
files = {c.split('\n')[0].split()[-1]:c.split('\n',1)[1] for c in cells if c.startswith('%%writefile')}
source = next(c for c in cells if 'we_cmd =' in c)
source = source[:source.index('if status:')]
temp=TemporaryDirectory()
source=source.replace('/kaggle/temp/wemm_preview', temp.name)
for fast in (True,False):
    commands = []
    args = dict.fromkeys(('B14 B25_14 AQ14V5 OQ4 N14B Q25_14 OURS_LINEAR OURS_DEB OURS_MBERT B8_INST '
                          'OURS_QDEPTH BL OURS_LLAMA WEMM_BASE OURS_WEMM DATA WEMM_CACHE FINAL_LOGITS '
                          'PREFIT GSQ_ASSETS').split(),'example_path')
    config = dict(keep=27,layers=[2],max_len=384,eos_id=12)
    args.update(FAST_COMMIT=fast,N14BC=config,Q25_14C=config,NB_T0=0,RUN_LIMIT_S=32400,
                MIX_FROM=10,sys=sys,os=os,json=json,KaggleInputs=types.SimpleNamespace(check=lambda:None),
                run=lambda cmd,env:commands.append(cmd))
    args.update(pd=pd,Path=Path,DATA=str(ROOT/'artifacts'/'qlora_data'))
    exec(source,args)
    we,base = commands
    assert ('--preview' in we)==('--preview' in base)==fast
    assert ('--gsq_dir' in base)==(not fast) and '--prefit_core' in base
    path=base[base.index('--data')+1]
    assert path==we[we.index('--data')+1]
    if fast:
        demo=pd.read_csv(Path(path)/'test.csv')
        reference=pd.read_csv(Path(path)/'train.csv')
        assert len(demo)==128 and demo.id.is_unique and len(reference)==384
        assert demo.id.tolist()[:3]==pd.read_csv(Path(args['DATA'])/'test.csv').id.tolist()
    else:
        assert path==args['DATA']
    assert we[we.index('--out')+1]==base[base.index('--wemm_cache')+1]
    assert len(json.loads(base[base.index('--models')+1]))==8
    for flag in base:
        if flag.startswith('--'):
            assert f'p.add_argument("{flag}"' in files['infer.py'],flag
temp.cleanup()
print('Preview and full commands OK')
# Execute the exact NumPy graph and the voter module, without importing CUDA-only dependencies.
runner=files['ours_runners.py']
cpu='''import time, numpy as np
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize
''' + runner[runner.index('TAU_SIM ='):runner.index('def _merge_lora_inplace')]
for name,code in [('ours_runners',cpu),('prompt_groups',files['prompt_groups.py']),('swap_votes',files['swap_votes.py'])]:
    mod = types.ModuleType(name)
    sys.modules[name]=mod
    exec(code,mod.__dict__)
from ours_runners import build_simknn_graph, center_self_included
from swap_votes import run_linear,mix_wemm
art = ROOT/'artifacts'
val = pd.read_parquet(art/'modernbert_large/official_val_540.parquet')
records = [np.load(art/f) for f in ['qwen8b_depth/s2_00135.npz','llama8b_depth/s2_00270.npz','wemm9/best_s2/int8.npz']]
labels=records[0]['classes'].tolist()
y=records[0]['y']
for record in records:
    assert record['ids'].tolist()==val.id.tolist()
    assert record['classes'].tolist()==labels and np.array_equal(record['y'],y)
    assert record['classes'][y].tolist()==val.model.tolist()
texts=val.text.tolist()
graph=build_simknn_graph(texts)
q,l,w = (record['logits'] for record in records)
base=softmax(.5*center_self_included(q,graph)/1.15+.5*center_self_included(l,graph),axis=1)
p=mix_wemm(base,w,graph,.4,print)
raw=.3*q/1.15+.3*l+.4*w
print('3-model proxy, raw and centered correct:',int((raw.argmax(1)==y).sum()),int((p.argmax(1)==y).sum()),'of',len(y))
assert (p.argmax(1)==y).sum()==374
z=run_linear(dict(ckpt=HERE.parent/'pool120k_dataset',w=.25),texts,labels,graph)
assert np.isfinite(z).all() and z.shape==p.shape
