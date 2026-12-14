"""Copy scored checkpoints and verify validation predictions locally."""
import json
from pathlib import Path
import shutil
import subprocess
import numpy as np
from safetensors import safe_open
import torch

here=Path(__file__).resolve().parent
out=here.parent/'artifacts/deberta_marked'
out.mkdir(exist_ok=True,parents=True)
session='ntl-mark-l4'
remote='/content/marked_run/'
cli=Path.home()/'.local/bin/colab'


def fetch(name):
    tmp=out/(name+'.part')
    for _ in range(3):
        try:
            subprocess.run([cli,'download','-s',session,remote+name,tmp],check=True,timeout=45,capture_output=True)
            break
        except (subprocess.CalledProcessError,subprocess.TimeoutExpired):
            continue
    else:
        subprocess.run(['bash',here/'transfer.sh','root@'+session+':'+remote+name,tmp],check=True,timeout=120)
    tmp.replace(out/name)
    return out/name


def backup():
    status=subprocess.check_output([cli,'status','-s',session],text=True)
    assert 'gpu-l4-s-ase1b1-1bnkf3c24a4cp' in status
    files=subprocess.check_output([cli,'ls','-s',session,remote],text=True)
    print(files)
    if 'settings.json' in files: fetch('settings.json')
    if 'metrics.jsonl' not in files: return
    scored={}
    for line in fetch('metrics.jsonl').read_text().splitlines():
        rec=json.loads(line)
        name=rec['name']
        file=name+'.npz'
        if not (out/file).exists(): fetch(file)
        with np.load(out/file) as z:
            assert z['logits'].shape==(540,18) and np.isfinite(z['logits']).all()
            assert abs((z['logits'].argmax(1)==z['y']).mean()-rec['accuracy'])<1e-6
        stage=name.split('_')[0]
        scored[stage]=max(scored.get(stage,(-1,)),(rec['balanced_accuracy'],-rec['loss'],name))
    for stage,(_,_,name) in scored.items():
        folder='best_'+stage
        path=out/folder
        if path.exists() and json.loads((path/'metrics.json').read_text())['name']==name: continue
        tmp=out/(folder+'.part')
        if tmp.exists(): shutil.rmtree(tmp)
        subprocess.run(['bash',here/'transfer.sh','-r','root@'+session+':'+remote+folder,tmp],check=True,timeout=900)
        assert json.loads((tmp/'metrics.json').read_text())['name']==name
        with safe_open(tmp/'model.safetensors',framework='pt') as f:
            assert f.get_tensor('classifier.weight').shape==(18,768)
        assert 'lex' in torch.load(tmp/'marks.pt',weights_only=True,map_location='cpu')
        assert all((tmp/n).is_file() for n in ('model.py','marks.py','spm.model','config.json','settings.json'))
        if path.exists(): shutil.rmtree(path)
        tmp.replace(path)
    print('verified',scored)
    if 'done.json' in files:
        assert len(scored)==2
        fetch('done.json')


if __name__=='__main__':
    backup()
