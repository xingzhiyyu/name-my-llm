from pathlib import Path
import os,zipfile
from fetch import digest,DEST
os.chdir(Path(__file__).resolve().parent)
files=[Path(s) for s in ['setup.sh','budget.py','README.md','requirements.txt','dataset.py','train.py','model.py','marks.py','predict.py','fetch.py','run.sh','base/config.json','base/spm.model','data/files.json']]
files+=sorted(Path('data').glob('*.parquet'))
assert len(files)==17
hashes={p:digest(p) for p in files+[DEST]}
for full in (False,True):
    paths=files+([DEST] if full else [])
    text=''.join(f'{hashes[p]}  {p}\n' for p in paths)
    if not full:Path('SHA256SUMS').write_text(text)
    name=Path('../debmark_4h'+('_full' if full else '')+'.zip')
    with zipfile.ZipFile(name,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=2) as z:
        for p in paths:
            z.write(p,'debmark_4h/'+str(p),compress_type=zipfile.ZIP_STORED if p==DEST else zipfile.ZIP_DEFLATED)
        z.writestr('debmark_4h/SHA256SUMS',text)
    with zipfile.ZipFile(name) as z:assert z.testzip() is None
    print(name,name.stat().st_size,digest(name),flush=True)
