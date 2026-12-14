"""Run only the proposed DeBERTa notebook branch on the remote GPU, print aggregates."""
import ast,base64,io,json,subprocess,zlib
from pathlib import Path
import pandas as pd

root=Path(__file__).resolve().parents[1]
nb=json.loads(next((root/'kaggle_submission/six_model_debmark_plus2_ab_kernel').glob('*.ipynb')).read_text())
s=''.join(nb['cells'][2]['source'])
start=s.index('import re\nimport unicodedata')
src='''import numpy as np,json,torch,tempfile,os,gc
from pathlib import Path
import base64,zlib
DEBERTA_BATCH_SIZE=24
''' + s[start:s.index('def predict_modernbert_logits(',start)]
val=pd.read_parquet(root/'artifacts/modernbert_large/official_val_540.parquet')
src += '\ndata='+repr(base64.b64encode(zlib.compress(val[['text','model']].to_json(orient='values').encode())))+'\n'
src+='''
rows=json.loads(zlib.decompress(base64.b64decode(data)))
classes=sorted(set(y for _,y in rows),reverse=True)
folder=Path(tempfile.gettempdir())/'ntl-priv-debmark-12500'
assert torch.cuda.is_available()
z=predict_deberta_logits([t for t,y in rows],folder,classes)
correct=sum(classes[i]==y for i,(_,y) in zip(z.argmax(1),rows))
print('FP16 correct',correct,'of',len(rows),'finite',np.isfinite(z).all(),'peakMB',round(torch.cuda.max_memory_allocated()/1e6))
assert correct>=285 and z.shape==(540,18)
'''
if __name__=='__main__':
    result=subprocess.run(['ssh','-F',str(Path.home()/'.ssh/cindy.conf'),'-o','BatchMode=yes','win-gpu-5-2',r'D:\dl-env\Scripts\python.exe -X utf8 -u -'],input=src,text=True,capture_output=True,errors="replace",timeout=360)
    print(result.stdout[-280:])
    if result.returncode:
     print(result.stderr[-850:])
     raise SystemExit(1)
