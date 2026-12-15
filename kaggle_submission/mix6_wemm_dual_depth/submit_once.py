"""Publish only the private Mix6 notebook. Competition submission requires --submit VERSION."""
import argparse
import fcntl
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from kagglesdk.kaggle_http_client import KaggleHttpClient
KaggleHttpClient._get_request_url=lambda self,service_name,request_name:f'https://www.kaggle.com/api/v1/{service_name}/{request_name}'
from kaggle import api

HERE=Path(__file__).resolve().parent
KERNEL='xingzhiyu111/name-that-llm-mix6-wemm-dual-depth'
COMP='name-that-llm'
TAG='Mix6-WeMM-DualDepth-DebMark'
DESC=TAG+' | vs 59876488: WeMM-9B INT8 S2 replaces Native vote (40%), Qwen3-8B + Llama-3.1-8B Depth S2 + DebMark 200k Plus2. Same Qwen groups, Gaussian Mix6, Sinkhorn, GSQ, GLM, Kimi, GPT ClassLM and ATLAS.'
MARKER=HERE/'submission_attempt.txt'
PUSH=HERE/'push.json'

def prior():
    for r in api.competition_submissions(COMP,page_size=100):
        if (r.description or '').startswith(TAG) or KERNEL in (r.url or ''):
            print('Existing entry',r.ref,r.status.name,r.public_score,r.error_description or '',flush=True)
            return r.ref
    return None

def check(version):
    import pandas as pd
    folder=HERE/f'preview-v{version}'
    folder.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=folder) as td:
        api.kernels_output(f'{KERNEL}/{version}',td,file_pattern=r'^(wemm_worker\.py|wemm_model\.py|depth\.py|debmark\.py|submission\.parquet|infer\.py|gauss\.py|qwen_groups\.py|v1_stage\.py|duel_apply\.py|kimi_plan\.py)$',page_size=100,force=True)
        available={p.name for p in Path(td).iterdir()}
        for p in Path(td).iterdir():
            p.replace(folder/p.name)
    logfile=KERNEL.split('/')[-1]+'.log'
    assert logfile in available
    log=''.join(r['data'] for r in json.loads((folder/logfile).read_text()))
    for msg in ('QDEPTH_FEATURES_OK (3, 4096)','gaussian head qdepth:', 'WEMM_INT8_OK','WEMM_VOTE_OK 3','SWAP_OK 3','MIX6_ASSETS_OK','MIX6_KIMI_ATLAS_OK','MIX6_DP_OK','qwen_groups: 2702 rows',
                'MIX6_TRAIN_GROUPS 2699','MIX6_GROUPS_OK 2699 3','MIX6_PREFLIGHT_OK','Verified rows 3'):
        assert msg in log,msg
    assert 'Traceback (most recent call last)' not in log
    sources=[''.join(c['source']) for c in json.loads((HERE/'mix6.ipynb').read_text())['cells']]
    for name in ('wemm_model.py','wemm_worker.py','depth.py','debmark.py','infer.py','gauss.py','qwen_groups.py','v1_stage.py','duel_apply.py','kimi_plan.py'):
        src=next(c.split('\n',1)[1] for c in sources if c.startswith('%%writefile '+name+'\n'))
        assert name in available and (folder/name).read_text().strip()==src.strip(),name
    out=folder/'submission.parquet'
    assert out.name in available and hashlib.sha256(out.read_bytes()).hexdigest() in log
    sub=pd.read_parquet(out)
    assert sub.columns.tolist()==['id','model'] and sub.id.tolist()==['00353fb1c541','005f5a9a6139','0062a53d5487']
    assert sub.model.notna().all()
    print('Verified preview',version,flush=True)

def main():
    p=argparse.ArgumentParser()
    a=p.add_mutually_exclusive_group()
    a.add_argument('--push',action='store_true')
    a.add_argument('--verify',type=int)
    a.add_argument('--submit',type=int)
    opt=p.parse_args()
    meta=json.loads((HERE/'kernel-metadata.json').read_text())
    assert meta['id']==KERNEL and meta['is_private'] is True and meta['enable_internet'] is False
    if prior():return 0
    if MARKER.exists():
        print('Review prior attempt, no retry',MARKER.read_text())
        return 0
    try:
        state=api.kernels_status(KERNEL)
    except Exception as e:
        missing=getattr(getattr(e,'response',None),'status_code',None)==404
        if not missing and isinstance(e,ValueError) and 'Cannot access kernel' in str(e) and KERNEL in str(e):
            missing=not any(k.ref==KERNEL for k in api.kernels_list(mine=True,page_size=100))
        if not missing:raise
        if PUSH.exists():raise RuntimeError('Previously pushed. Reconcile the version first.')
        if not opt.push:
            print('Not yet published')
            return 0
        r=api.kernels_push(str(HERE),acc='NvidiaTeslaT4')
        print(str(r),flush=True)
        if r.error and 'Maximum batch GPU session count' in r.error:return 2
        assert not r.error and r.version_number and KERNEL in r.url
        PUSH.write_text(str(r))
        return 2
    print(KERNEL,state.status.name,(state.failure_message or '')[:400],flush=True)
    if state.status.name in ('RUNNING','QUEUED','PENDING','CANCEL_REQUESTED'):return 2
    v=opt.verify or opt.submit
    if v is None:return 0
    assert state.status.name=='COMPLETE' and v>0
    check(v)
    if not opt.submit or prior():return 0
    assert api.competition_get_submission_limits(COMP).num_allowed_now>0
    with MARKER.open('x') as f:print(TAG,KERNEL,v,file=f)
    receipt=api.competition_submit_code('submission.parquet',DESC,COMP,KERNEL,v)
    print('Receipt',receipt,flush=True)
    with MARKER.open('a') as f:print(receipt,file=f)
    assert prior()==receipt.ref and receipt.ref
    return 0

if __name__=='__main__':
    with Path(__file__).open() as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        raise SystemExit(main())
