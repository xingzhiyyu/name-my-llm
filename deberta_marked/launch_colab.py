import os,fcntl,subprocess,sys,time
from pathlib import Path

def run():
    os.chdir('/content')
    env=dict(os.environ,USE_TF='0',PYTHONPATH='/content/deps',
             PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True')
    with open('marked.lock','a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX | fcntl.LOCK_NB)
        while not Path('pool.pt').exists():
            assert 'Traceback' not in Path('encode.log').read_text()
            time.sleep(3)
        for opts in [['--tokens','8192'],[],['--tokens','2048'],['--tokens','1024','--checkpointing']]:
            with open('train.log','a') as log:
                result=subprocess.run([sys.executable,'-u','train.py',*sys.argv[1:],*opts],env=env,
                         stdout=log,stderr=subprocess.STDOUT,pass_fds=(lock.fileno(),))
            if not result.returncode:
                return
            if 'out of memory' not in Path('train.log').read_text()[-2000:].lower():
                break
            Path('train.log').replace('oom.log')
        raise RuntimeError('Check train.log')
run()
