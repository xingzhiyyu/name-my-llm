"""Start the lock-protected runner independently of the CLI socket."""
from pathlib import Path
import subprocess

if __name__=='__main__':
    source=Path(__file__).with_name('launch_colab.py').read_text()
    code=f"""
import subprocess,sys,os
from pathlib import Path
os.chdir('/content')
if not Path('marked_run/done.json').exists():
    p=subprocess.Popen([sys.executable,'-u','-c',{source!r}],stdin=subprocess.DEVNULL,stdout=open('runner.log','a'),stderr=subprocess.STDOUT,start_new_session=True)
    print('Runner',p.pid)
"""
    subprocess.run(['colab','exec','-s','ntl-mark-l4','--timeout','60'],input=code,text=True,check=True)
