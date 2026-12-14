"""Pass ModelScope credentials via encrypted stdin only, with no local model transfer."""
import shlex
import subprocess
import sys
from pathlib import Path

session = 'ntl-llama-depth-a100'
instance = 'gpu-a100-s-usc1c0-ia5lb51k4uqi'
key = '/tmp/ntl_llama_depth_key'
if not Path(key).exists():
    subprocess.run(['ssh-keygen', '-q', '-t', 'ed25519', '-N', '', '-f', key], check=True)
assert instance in subprocess.check_output(['colab', 'status', '-s', session], text=True)
token = next(
    x.split('=', 1)[1].strip().strip('"\'')
    for x in Path('.env').read_text().splitlines()
    if x.startswith('MODELSCOPE_API_TOKEN=')
)
extra = sys.argv[1:]
runner = f"""import subprocess, sys, os
os.chdir('/content')
token = sys.stdin.readline()
with open('cloud.log', 'a') as log:
    p = subprocess.Popen(
        ['flock', '-n', 'cloud.lock', 'python', '-u', 'cloud_save.py', *{extra!r}],
        stdin=subprocess.PIPE, stdout=log, stderr=subprocess.STDOUT,
        start_new_session=True, env=dict(os.environ, PYTHONPATH='/content/mshub'),
    )
    p.stdin.write(token.encode())
    p.stdin.close()
    print('Remote uploader', p.pid)
"""
cmd = 'python -c ' + shlex.quote(runner)
p = subprocess.run(
    ['colab', 'ssh', '-s', session, '-i', key, '--', cmd],
    input=token + '\n', text=True, capture_output=True, timeout=900,
)
print((p.stdout + p.stderr).replace(token, '***')[-1150:])
raise SystemExit(p.returncode)
