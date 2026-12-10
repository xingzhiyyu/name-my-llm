"""Launch a persistent remote job; stdout/stderr stay in the experiment folder."""
import json
import os
from pathlib import Path
import subprocess
import sys

root = Path(__file__).resolve().parent
name, script, *args = sys.argv[1:]
logs = root / 'logs'
logs.mkdir(exist_ok=True)
env = os.environ.copy()
env.update(OMP_NUM_THREADS='4', OPENBLAS_NUM_THREADS='4', MKL_NUM_THREADS='4', PYTHONUNBUFFERED='1', PYTHONUTF8='1')
with (logs / f'{name}.log').open('w', encoding='utf-8') as log:
    child = subprocess.Popen([sys.executable, '-u', str(root / script), *args], cwd=root,
                             env=env, stdout=log, stderr=subprocess.STDOUT,
                             creationflags=subprocess.CREATE_NEW_PROCESS_GROUP)
receipt = {'pid': child.pid, 'host': __import__('platform').node(), 'cwd': str(root),
           'python': sys.executable, 'script': script, 'args': args, 'log': str(logs / f'{name}.log')}
(logs / f'{name}_receipt.json').write_text(json.dumps(receipt, indent=2), encoding='utf-8')
print(json.dumps(receipt, indent=2))
sys.stdout.flush()
# Windows OpenSSH job objects terminate detached children at session exit.
# Keep the SSH job alive until its child completes; callers use exec sessions.
raise SystemExit(child.wait())
