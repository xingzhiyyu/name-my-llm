"""Run locally after setup_colab.py. Upload only data and code to the named A100."""
from pathlib import Path
import hashlib, subprocess, tempfile
from concurrent.futures import ThreadPoolExecutor

name='ntl-nb3-atlas-wide'
folder=Path('artifacts/nanbeige_atlas/wide')
status=subprocess.check_output(['colab','status','-s',name],text=True)
assert 'a100' in status.lower(),status
def upload(src):
    remote='content/nb3_wide/'+src.name
    subprocess.run(['colab','upload','-s',name,str(src),remote],check=True,timeout=240)
    print('Uploaded',src.name,flush=True)
for kind in ['code','data']:
    p=folder/(kind+'.tar')
    sha=hashlib.file_digest(p.open('rb'),'sha256').hexdigest()
    with tempfile.TemporaryDirectory() as tmp:
        parts=[]
        with p.open('rb') as f:
            while chunk:=f.read(8*1024**2):
                piece=Path(tmp)/(p.name+'.%03d'%len(parts))
                piece.write_bytes(chunk)
                parts.append(piece)
        with ThreadPoolExecutor(3) as pool:
            list(pool.map(upload,parts))
    code=f"""from pathlib import Path
import hashlib,subprocess
root=Path('/content/nb3_wide')
assert not (root/'train.pid').exists()
archive=root/'{p.name}'
with archive.open('wb') as f:
    for i in range({len(parts)}):
        f.write((root/(archive.name+'.%03d'%i)).read_bytes())
assert hashlib.sha256(archive.read_bytes()).hexdigest()=='{sha}'
subprocess.run(['tar','-xf',str(archive)],cwd=root,check=True)
print('verified',archive.name)
"""
    subprocess.run(['colab','exec','-s',name],input=code,text=True,check=True,timeout=90)
