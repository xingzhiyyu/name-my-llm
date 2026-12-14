"""Remote ModelScope -> Kaggle transfer. No local weight or prediction files."""
import subprocess,time,json,sys
from pathlib import Path
from kaggle import api
from modelscope_hub import HubApi

slug='name-that-llm-debmark-200k-plus2'
owner='xingzhiyu111'
repo='omoom0/ntl-deberta-marked-200k-1213'
remote=r'''
import urllib.request as u,urllib.error,hashlib,tempfile,os,time
from pathlib import Path
cache=Path(tempfile.gettempdir())/'ntl-priv-debmark-12500'
cache.mkdir(exist_ok=True)
class NoLeak(u.HTTPRedirectHandler):
    def redirect_request(self,req,*args):
        req2=super().redirect_request(req,*args)
        if req2 is not None:req2.remove_header('Authorization')
        return req2
op=u.build_opener(NoLeak)
def process():
    for name,n,sha,url in tasks:
        p=cache/name
        from concurrent.futures import ThreadPoolExecutor
        base='https://modelscope.cn/api/v1/models/'+repo+'/repo?Revision=master&FilePath=plus2%2Fbest_s1%2F'+name
        def piece(bounds):
            a,b=bounds
            for attempt in range(5):
                try:
                    req=u.Request(base,headers={'Authorization':'Bearer '+key,'Range':f'bytes={a}-{b}'})
                    with op.open(req,timeout=55) as r:
                        if r.status==206:
                            assert r.headers.get('Content-Range','').startswith(f'bytes {a}-{b}/')
                        elif a or b!=n-1:raise ValueError('range')
                        blob=r.read(b-a+1)
                        assert len(blob)==b-a+1
                        return blob
                except Exception as e:
                    print('download retry',name,a,type(e).__name__,getattr(e,'code',0),flush=True)
                    time.sleep(attempt+1)
            raise RuntimeError('range failed')
        start=p.stat().st_size if p.exists() else 0
        if start<n:
            chunk=12*1024**2
            ranges=[(a,min(a+chunk,n)-1) for a in range(start,n,chunk)]
            with ThreadPoolExecutor(max_workers=6) as pool,p.open('ab') as out:
                for ix,part in enumerate(pool.map(piece,ranges)):
                    out.write(part)
                    if ix%6==0: print('received',out.tell(),flush=True)
        with p.open('rb') as f:
            assert p.stat().st_size==n and hashlib.file_digest(f,'sha256').hexdigest()==sha
        print('verified source',name,n,flush=True)
        pos=0
        with p.open('rb') as f:
            while pos<n:
                for attempt in range(6):
                    try:
                        f.seek(pos)
                        buf=f.read(16*1024*1024)
                        req=u.Request(url,data=buf,method='PUT',headers={'Content-Range':f'bytes {pos}-{pos+len(buf)-1}/{n}','Content-Type':'application/octet-stream'})
                        try:
                            with u.urlopen(req,timeout=140) as r: assert r.status in (200,201)
                            pos=n
                        except urllib.error.HTTPError as e:
                            if e.code!=308:raise
                            end=int(e.headers['Range'].split('-')[-1])+1
                            assert pos<end<=n
                            pos=end
                        if pos==n or pos%(128*1024*1024)==0:print('uploaded',name,pos,flush=True)
                        break
                    except Exception as e:
                        print('upload retry',name,type(e).__name__,getattr(e,'code',0),flush=True)
                        time.sleep(2+attempt)
                else: raise RuntimeError('upload failed')
    print('TRANSFER_OK')
try:process()
except Exception as e:print('failed',type(e).__name__);raise SystemExit(1)
'''
def main():
    key=next(x.split('=',1)[1].strip().strip('"\'') for x in Path('.env').read_text().splitlines() if x.startswith('MODELSCOPE_API_TOKEN='))
    hub=HubApi(token=key,endpoint='https://modelscope.cn')
    files={f.path.split('/')[-1]:f for f in hub.list_repo_files(repo,'model') if f.path.startswith('plus2/best_s1/')}
    g=api._upload_blob.__globals__
    req=g['ApiCreateDatasetRequest']()
    req.title='Name That LLM DebMark 200k Plus2'
    req.slug=slug
    req.owner_slug=owner
    req.license_name='CC-BY-SA-4.0'
    req.description='DeBERTa-v3-base with trained lexical and surface embeddings, Open Pool v20 clean 200k, two additional epochs. No competition texts or predictions.'
    req.is_private=True
    req.files=[]
    tasks=[]
    with api.build_kaggle_client() as client:
        for name in ('config.json','settings.json','marks.pt','spm.model','model.safetensors'):
            f=files[name]
            r=g['ApiStartBlobUploadRequest']()
            r.type=g['ApiBlobType'].DATASET
            r.name=name
            r.content_length=f.size
            r.last_modified_epoch_seconds=int(time.time())
            res=client.blobs.blob_api_client.start_blob_upload(r)
            x=g['UploadFile']()
            x.token=res.token
            req.files.append(api._new_file(x))
            tasks.append((name,f.size,f.sha256,res.create_url.replace('https://www.googleapis.com/upload/storage/', 'https://storage.googleapis.com/upload/storage/')))
    assert len(req.files)==5 and len(str(req))>200
    src='key,repo,tasks='+repr((key,repo,tasks))+'\n'+remote
    p=subprocess.Popen(['ssh','-F',str(Path.home()/'.ssh/cindy.conf'),'-o','BatchMode=yes','win-gpu-5-2',r'D:\dl-env\Scripts\python.exe -'],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.DEVNULL,text=True)
    p.stdin.write(src)
    p.stdin.close()
    ok=False
    for line in p.stdout:
        if line.startswith(('received','verified source','uploaded ','upload retry','download retry','failed ','TRANSFER_OK')):
            print(line.strip(),flush=True)
        ok|=line.strip()=='TRANSFER_OK'
    assert p.wait()==0 and ok
    with api.build_kaggle_client() as client:
        for attempt in range(4):
            try:
                res=client.datasets.dataset_api_client.create_dataset(req)
                print(res.status,str(res.error)[:160],flush=True)
                if res.error:raise RuntimeError('Create dataset rejected')
                break
            except Exception as e:
                print('dataset creation',type(e).__name__,flush=True)
                if attempt==3:raise SystemExit(1)
                time.sleep(5)
                try:
                    state=api.dataset_status(owner+'/'+slug)
                except Exception:continue
                print('existing dataset',state,flush=True)
                break
if __name__=='__main__':main()
