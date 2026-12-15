"""Start the lock-protected runner independently of the CLI socket."""
from pathlib import Path
import subprocess
import sys

if __name__ == '__main__':
    session = sys.argv[1] if len(sys.argv) > 1 else 'ntl-q8embed-depth'
    quant = sys.argv[2] if len(sys.argv) > 2 else 'fp8'
    tokens = sys.argv[3] if len(sys.argv) > 3 else ''
    ckpt = sys.argv[4] if len(sys.argv) > 4 else '0'
    source = Path(__file__).with_name('launch_colab.py').read_text()
    code = f"""
import subprocess, sys, os
from pathlib import Path
os.chdir('/content')
env = dict(os.environ, NTL_QUANT={quant!r}, NTL_TOKENS={tokens!r}, NTL_CKPT={ckpt!r})
if not Path('qwen_embed_depth_run/done.json').exists():
    p = subprocess.Popen(
        [sys.executable, '-u', '-c', {source!r}],
        stdin=subprocess.DEVNULL,
        stdout=open('runner.log', 'a'),
        stderr=subprocess.STDOUT,
        start_new_session=True,
        env=env,
    )
    print('Runner', p.pid, 'quant', {quant!r}, 'tokens', {tokens!r}, 'ckpt', {ckpt!r})
else:
    print('Already done')
"""
    subprocess.run(['colab', 'exec', '-s', session, '--timeout', '60'], input=code, text=True, check=True)
