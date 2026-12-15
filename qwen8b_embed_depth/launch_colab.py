"""Lock-protected Colab trainer launcher for Qwen3-Embedding-8B 8-bit LoRA."""
import fcntl
import os
from pathlib import Path
import subprocess
import sys
import time


def train_in_kernel():
    os.chdir('/content')
    quant = os.environ.get('NTL_QUANT', 'int8_ao')
    tokens_pref = os.environ.get('NTL_TOKENS', '4096')
    ckpt_pref = os.environ.get('NTL_CKPT', '1') == '1'
    env = dict(os.environ, USE_TF='0', PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True')
    backup_args = []
    if Path('/content/drive/MyDrive').is_dir():
        backup_args = ['--backup-dir', '/content/drive/MyDrive/name-llm/qwen8b_embed_depth']
    with open('training.lock', 'a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for _ in range(300):
            status = Path('base.log').read_text() if Path('base.log').exists() else ''
            if 'BASE_READY' in status or 'Traceback' in status:
                break
            time.sleep(2)
        assert 'BASE_READY' in Path('base.log').read_text(), 'BASE_READY not found in base.log'
        assert not Path('qwen_embed_depth_run/done.json').exists(), 'Already done'
        attempts = []
        if tokens_pref:
            opts = ['--quant', quant, '--tokens', tokens_pref]
            if ckpt_pref:
                opts.append('--checkpointing')
            attempts.append(opts)
        attempts.extend([
            ['--quant', quant, '--tokens', '1792'],
            ['--quant', quant, '--tokens', '4096', '--checkpointing'],
            ['--quant', 'int8_ao', '--tokens', '6144', '--checkpointing'],
        ])
        for opts in attempts:
            with open('train.log', 'a', buffering=1) as log:
                with subprocess.Popen([sys.executable, '-u', 'train.py', *backup_args, *opts], env=env,
                                      stdout=log, stderr=subprocess.STDOUT, pass_fds=(lock.fileno(),)) as p:
                    Path('train.pid').write_text(str(p.pid))
                    print('Started', p.pid, opts, backup_args, flush=True)
                    p.wait()
                    if not p.returncode:
                        print('Training complete', flush=True)
                        return
                    tail = Path('train.log').read_text()[-1600:].lower()
                    if 'out of memory' not in tail:
                        break
                    Path('train.log').replace('train.oom.log')
        raise RuntimeError('Check /content/train.log')


train_in_kernel()
