"""Run with colab exec -s ntl-llama-depth-a100 --timeout 0 -f llama8b_depth/launch_colab.py."""
import fcntl
import os
from pathlib import Path
import subprocess
import sys
import time


def train_in_kernel():
    os.chdir('/content')
    env = dict(os.environ, USE_TF='0', PYTHONPATH='/content/deps',
               PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True')
    backup_args = []
    if Path('/content/drive/MyDrive').is_dir():
        backup_args = ['--backup-dir', '/content/drive/MyDrive/name-llm/llama8b_depth']
    with open('training.lock', 'a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for _ in range(300):
            status = Path('base.log').read_text() if Path('base.log').exists() else ''
            if 'BASE_READY' in status or 'Traceback' in status:
                break
            time.sleep(2)
        assert 'BASE_READY' in Path('base.log').read_text()
        assert not Path('llama_depth_run/done.json').exists()
        for opts in (['--tokens', '1280'], ['--tokens', '3072', '--checkpointing']):
            with open('train.log', 'a', buffering=1) as log:
                with subprocess.Popen([sys.executable, '-u', 'train.py', *backup_args, *opts], env=env,
                                      stdout=log, stderr=subprocess.STDOUT, pass_fds=(lock.fileno(),)) as p:
                    Path('train.pid').write_text(str(p.pid))
                    print('Started', p.pid, opts, backup_args, flush=True)
                    p.wait()
                    if not p.returncode:
                        print('Training complete', flush=True)
                        return
                    if 'out of memory' not in Path('train.log').read_text()[-1600:].lower():
                        break
                    if '--checkpointing' in opts:
                        break
                    Path('train.log').replace('train.oom.log')
        raise RuntimeError('Check /content/train.log')


train_in_kernel()
