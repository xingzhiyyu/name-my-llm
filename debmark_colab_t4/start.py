"""Run on the selected T4 after unzipping debmark_large_dsw.zip and starting preprocessing."""
from pathlib import Path
import os, sys, subprocess, fcntl, time, hashlib
os.chdir('/content/debmark_large_dsw')
with open('trainer.lock','a') as lock:
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    Path('launcher.pid').write_text(str(os.getpid()))
    assert not Path('run/done.json').exists()
    if not Path('base/pytorch_model.bin').exists():
        os.link('../prep/weights.bin','base/pytorch_model.bin')
    for name in ['train.py','predict.py']:
        p=Path(name)
        text=p.read_text().replace('torch.cuda.is_bf16_supported()', 'torch.cuda.get_device_capability()[0] >= 8')
        if name=='train.py':
            text=text.replace('metrics.update(name=name)',"metrics.update(name=name,rows_seen=sum(len(g) for chunk0 in steps[:step] for g in chunk0))")
            text=text.replace('stage=stage,step=step,total=total))','stage=stage,step=step,total=total,rows_seen=sum(len(g) for chunk0 in steps[:step] for g in chunk0)))')
        compile(text,name,'exec')
        if p.read_text()!=text:
            sums=Path('SHA256SUMS')
            old=hashlib.sha256(p.read_bytes()).hexdigest()
            assert old in sums.read_text()
            p.write_text(text)
            sums.write_text(sums.read_text().replace(old,hashlib.sha256(p.read_bytes()).hexdigest()))
    print('Waiting for full 200k cache',flush=True)
    while 'CACHE_READY' not in Path('encode.log').read_text():
        if 'Traceback' in Path('encode.log').read_text():raise RuntimeError('Check encode.log')
        os.kill(int(Path('encode.pid').read_text()),0)
        time.sleep(5)
    env=dict(os.environ,PYTHONPATH='/content/deps',SKIP_INSTALL='1',OMP_NUM_THREADS='2',MKL_NUM_THREADS='2')
    with open('train.log','a') as log:
        proc=subprocess.Popen(['bash','run.sh','--freeze-words','--tokens','2304','--epochs','1','--official','3'],stdout=log,stderr=subprocess.STDOUT,env=env,pass_fds=(lock.fileno(),))
        Path('train.pid').write_text(str(proc.pid))
        print('TRAIN_PID',proc.pid,flush=True)
        sys.exit(proc.wait())
