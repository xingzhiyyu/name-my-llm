"""Pass credentials via encrypted stdin only, with no local model transfer."""
import subprocess
from pathlib import Path
session='ntl-mark-l4'
assert 'gpu-l4-s-ase1b1-1bnkf3c24a4cp' in subprocess.check_output(['colab','status','-s',session],text=True)
token=next(x.split('=',1)[1].strip().strip('"\'') for x in Path('.env').read_text().splitlines() if x.startswith('MODELSCOPE_API_TOKEN='))
import shlex
runner="""import subprocess,sys,os
os.chdir('/content')
token=sys.stdin.readline()
with open('cloud.log','a') as log:
    p=subprocess.Popen(['flock','-n','cloud.lock','python','-u','cloud_save.py'],stdin=subprocess.PIPE,stdout=log,stderr=subprocess.STDOUT,start_new_session=True,env=dict(os.environ,PYTHONPATH='/content/mshub'))
    p.stdin.write(token.encode())
    p.stdin.close()
    print('Remote uploader',p.pid)
"""
cmd='python -c '+shlex.quote(runner)
p=subprocess.run(['colab','ssh','-s',session,'-i','/tmp/ntl_mark_key','--',cmd],input=token+'\n',text=True,capture_output=True,timeout=900)
print((p.stdout+p.stderr).replace(token,'***')[-1150:])
raise SystemExit(p.returncode)
