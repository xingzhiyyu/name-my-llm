"""Run on Colab. Send selected experiment outputs directly to private ModelScope storage."""
from pathlib import Path
import sys,hashlib,shutil,json,os,tempfile
from modelscope_hub import HubApi

def digest(p):
    with p.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()

def save():
    api=HubApi(token=sys.stdin.readline().strip(),endpoint='https://modelscope.cn')
    repo='omoom0/ntl-deberta-marked-200k-1213'
    info=api.get_repo(repo,'model')
    assert info.private and info.visibility==1 and info.id==repo
    os.chdir('/content')
    src=Path('marked_run')
    settings=json.loads((src/'settings.json').read_text())
    prefix='plus2/' if settings.get('source')=='s1_05000' else ''
    with tempfile.TemporaryDirectory(dir='/content') as d:
        dst=Path(d)
        for stage in ['best_s1','best_s2']:
            if (src/stage/'metrics.json').exists():
                shutil.copytree(src/stage,dst/stage,copy_function=os.link)
        for p in [*src.glob('s?_*.npz'),src/'metrics.jsonl',src/'settings.json',src/'done.json',Path('train.log'),Path('encode.log'),Path('train.py'),Path('data.py')]:
            if p.exists():shutil.copy2(p,dst/p.name)
        meta=[json.loads(x) for x in (dst/'metrics.jsonl').read_text().splitlines()]
        print('SCORES',[(r['name'],round(r['balanced_accuracy'],5)) for r in meta],flush=True)
        for s in {r['name'][:2] for r in meta}:
            best=max((r for r in meta if r['name'].startswith(s)),key=lambda r:(r['balanced_accuracy'],-r['loss']))
            assert json.loads((dst/('best_'+s)/'metrics.json').read_text())['name']==best['name']
        manifest={str(p.relative_to(dst)):dict(size=p.stat().st_size,sha256=digest(p)) for p in dst.rglob('*') if p.is_file()}
        (dst/'manifest.json').write_text(json.dumps(manifest,indent=2))
        api.upload_folder(repo,'model',dst,path_in_repo=prefix.rstrip('/'),commit_message=prefix+'Validation '+meta[-1]['name'],max_workers=3,disable_tqdm=True)
        files={f.path.removeprefix(prefix):f for f in api.list_repo_files(repo,'model',recursive=True) if f.path.startswith(prefix)}
        for k,v in manifest.items():
            assert k in files and files[k].size==v['size'], k
            if files[k].sha256: assert files[k].sha256==v['sha256'], k
        print('VERIFIED',repo,len(manifest),'hashes',sum(bool(files[k].sha256) for k in manifest),flush=True)
if __name__=='__main__':
    try: save()
    except Exception as e:
        import traceback
        traceback.print_tb(e.__traceback__,limit=5)
        print(type(e).__name__,str(e)[:110] if isinstance(e,AssertionError) else 'cloud save failed')
        sys.exit(1)
