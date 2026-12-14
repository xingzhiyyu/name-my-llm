"""Operate only on the selected, already allocated Colab L4."""
from pathlib import Path
import argparse, subprocess, shlex, sys

p=argparse.ArgumentParser()
p.add_argument('endpoint')
p.add_argument('action',choices=['prepare','restore','save','check','start'])
a=p.parse_args()
session='ntl-mark-plus2'
here=Path(__file__).resolve().parent
root=here.parent
status=subprocess.check_output(['colab','status','-s',session],text=True)
assert a.endpoint.startswith('gpu-l4-') and f'[{session}] {a.endpoint} | Hardware: L4' in status
key=Path('/tmp/ntl_mark_key')
if not key.exists():
    subprocess.run(['ssh-keygen','-q','-t','ed25519','-N','','-f',key],check=True)

def ssh(cmd,secret=False):
    token=''
    if secret:
        token=next(x.split('=',1)[1].strip().strip('"\'') for x in (root/'.env').read_text().splitlines() if x.startswith('MODELSCOPE_API_TOKEN='))
        assert token
    res=subprocess.run(['colab','ssh','-s',session,'-i',str(key),'--','cd /content && '+cmd],text=True,
                       input=token+'\n' if secret else '',capture_output=True,timeout=120)
    msg=res.stdout
    if secret: msg=msg.replace(token,'***')
    print(msg[-700:])
    if res.returncode: raise SystemExit(res.returncode)

def launch(command,log,secret=False):
    runner="""import subprocess,sys,os
token=sys.stdin.readline() if SECRET else ''
with open(LOG,'a') as log:
    proc=subprocess.Popen(['flock','-n',LOG+'.lock',*COMMAND],stdout=log,stderr=subprocess.STDOUT,stdin=subprocess.PIPE,start_new_session=True)
    if token: proc.stdin.write(token.encode())
    proc.stdin.close()
    print('Remote process',proc.pid)
"""
    runner='SECRET=%r;LOG=%r;COMMAND=%r\n'%(secret,log,command)+runner
    ssh('python -c '+shlex.quote(runner),secret)

if a.action=='prepare':
    files=[here/n for n in 'setup_plus.sh restore.py train.py marks.py model.py data.py cloud_save.py launch_colab.py'.split()]
    files+=[root/'.model_cache/deberta-v3-base/spm.model']
    files+=[root/'artifacts/modernbert_large'/n for n in 'clean_200k_report.json official_train_2159.parquet official_val_540.parquet open_pool_clean_200k.parquet'.split()]
    for f in files:
        for attempt in range(3):
            if subprocess.run(['colab','upload','-s',session,f,'/content/'+f.name],capture_output=True,timeout=240).returncode==0: break
        else: raise RuntimeError(f.name)
        print('uploaded',f.name,flush=True)
    launch(['bash','setup_plus.sh'],'setup.log')
elif a.action=='check':
    ssh('for f in setup encode restore runner train cloud; do if test -f $f.log; then echo "$f"; tail -1 $f.log|cut -c1-110; fi; done; if test -f marked_run/metrics.jsonl; then tail -1 marked_run/metrics.jsonl|cut -c1-135; fi')
elif a.action=='restore':
    launch(['env','PYTHONPATH=/content/mshub','python','-u','restore.py'],'restore.log',True)
elif a.action=='save':
    launch(['env','PYTHONPATH=/content/mshub','python','-u','cloud_save.py'],'cloud.log',True)
elif a.action=='start':
    gate="""import os,time
from pathlib import Path
for i in range(900):
    s=Path('restore.log').read_text(errors='replace')
    if 'PARENT_VERIFIED' in s:
        os.execlp('python','python','-u','launch_colab.py','--extra-pool','2','--base','parent/best_s1')
    time.sleep(2)
raise TimeoutError('No verified parent')
"""
    launch(['python','-u','-c',gate],'runner.log')
