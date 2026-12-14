"""Cindy pre-run check. Copy new snapshots locally, wake on errors or milestones."""
import json
import os
from pathlib import Path
import subprocess
import time
import zipfile

root = Path(__file__).resolve().parents[1]/'artifacts/qwen8b_depth'
root.mkdir(exist_ok=True, parents=True)
cli = str(Path.home()/'.local/bin/colab')
session = 'ntl-q8-a100'


def call(command, *args, timeout=90):
    for attempt in range(3):
        try:
            return subprocess.check_output([cli,command,'-s',session,*map(str,args)],
                                           text=True,timeout=timeout,stderr=subprocess.STDOUT)
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as exc:
            print('Colab',command,args[0],type(exc).__name__,'attempt',attempt+1,flush=True)
            if attempt == 2:
                raise
            time.sleep(2**attempt)


def download(name, local, large=False):
    temp = root/(local+'.part')
    if not large:
        call('download','/content/'+name,temp)
    else:
        subprocess.run(['bash',str(Path(__file__).with_name('transfer.sh')),
                        'root@ntl-q8-a100:/content/'+name,str(temp)],check=True,timeout=600,
                       env={**os.environ,'PATH':str(Path(cli).parent)+':/usr/bin:/bin'})
        with zipfile.ZipFile(temp) as z:
            assert z.testzip() is None
    temp.replace(root/local)


def check():
    download('train.log','train.log')
    log = (root/'train.log').read_text()
    print(log[-550:])
    marker = root/'progress.json'
    old = json.loads(marker.read_text()) if marker.exists() else {}
    files = call('ls','/content/depth_run').split()
    state = dict(length=len(log), time=time.time(), snap=old.get('snap'), metrics=old.get('metrics',0))
    if 'metrics.jsonl' in files:
        download('depth_run/metrics.jsonl','metrics.jsonl')
        records = [json.loads(line) for line in (root/'metrics.jsonl').read_text().splitlines()]
        for rec in records:
            name = rec['name']+'.npz'
            if not (root/name).exists():
                download('depth_run/'+name,name)
        state['metrics'] = len(records)
    if 'first50.pt' in files and not (root/'first50.pt').exists():
        download('depth_run/first50.pt','first50.pt',True)
    if 'step.txt' in files:
        download('depth_run/step.txt','step.txt')
        snap = (root/'step.txt').read_text().strip()
        if snap != state['snap']:
            if snap == '1 50' and (root/'first50.pt').exists():
                tmp = root/'first50.link'
                tmp.unlink(missing_ok=True)
                tmp.hardlink_to(root/'first50.pt')
                tmp.replace(root/'resume.pt')
            else:
                download('depth_run/resume.pt','resume.pt',True)
            state['snap'] = snap
    if 'done.json' in files or 'DONE' in log or 'Traceback' in log:
        return 0
    if old.get('length') == len(log):
        state['time'] = old['time']
        if time.time()-old['time'] > 1200:
            return 0
    marker.write_text(json.dumps(state))
    return 0 if state['metrics'] > old.get('metrics',0) else 2


if __name__ == '__main__':
    try:
        code = check()
    except Exception as exc:
        print('Check failed', type(exc).__name__)
        code = 0
    print('CINDY_PRECHECK_OK')
    raise SystemExit(code)
