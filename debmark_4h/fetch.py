"""Pin the Microsoft pretraining checkpoint from ModelScope, never contact HF."""
from pathlib import Path
import hashlib,os,subprocess
DEST=Path('base/pytorch_model.bin')
SHA='dd5b5d93e2db101aaf281df0ea1216c07ad73620ff59c5b42dccac4bf2eef5b5'
SIZE=873673253
URL='https://modelscope.cn/models/microsoft/deberta-v3-large/resolve/master/pytorch_model.bin'

def digest(p):
    sha=hashlib.sha256()
    with p.open('rb') as f:
        for data in iter(lambda:f.read(2**22),b''): sha.update(data)
    return sha.hexdigest()

def fetch():
    if DEST.exists():
        if digest(DEST)!=SHA: raise ValueError('Wrong base/pytorch_model.bin SHA256. Move it aside and rerun.')
    else:
        p=DEST.with_suffix('.part')
        for retry in range(2):
            if p.exists() and p.stat().st_size>=SIZE and digest(p)!=SHA: p.unlink()
            if not p.exists() or p.stat().st_size!=SIZE:
                print('Downloading microsoft/deberta-v3-large from ModelScope',flush=True)
                r=subprocess.run(['curl','-fLSs','--retry','4','--connect-timeout','25','--speed-time','90',
                                  '--speed-limit','2048','-C','-','-o',str(p),URL])
                if r.returncode==33 and retry==0:
                    p.unlink(missing_ok=True)
                    continue
                r.check_returncode()
            if digest(p)==SHA:
                os.replace(p,DEST)
                break
        else: raise RuntimeError('Bad SHA256 for downloaded checkpoint')
    print('Microsoft pretrained weights SHA256 OK')
if __name__=='__main__':fetch()
