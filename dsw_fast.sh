#!/usr/bin/env bash
set -euo pipefail
cd "${GEMMA_DIR:-/mnt/workspace/gemma4_12b_a10}"
if pgrep -f '(^|/| )download_model[.]py( |$)' >/dev/null || pgrep -f '^curl .*model[.]safetensors' >/dev/null; then
    echo '请先用 Ctrl+C 停止原下载，再重新执行本脚本。'
    exit 1
fi
python3 -u - <<'PY'
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import fcntl,hashlib,os,re,subprocess,tempfile,time

URL='https://modelscope.cn/models/Google/gemma-4-12B/resolve/master/model.safetensors'
SIZE=23919549408
SHA='fe054ae05ff7f44318fd8ae90d58992531455c7ed31356704088f0f2d8c8009a'
dest=Path('model/model.safetensors')
part=Path(str(dest)+'.part')
lock=Path('model/.fast.lock').open('a')
fcntl.flock(lock, fcntl.LOCK_EX|fcntl.LOCK_NB)
workers=max(1,min(16,int(os.environ.get('JOBS','8'))))
block=16*1024**2

def fetch(start, length):
    end=min(start+length,SIZE)-1
    for attempt in range(4):
        with tempfile.TemporaryDirectory(dir='model') as folder:
            headers=Path(folder)/'headers'
            body=Path(folder)/'data'
            r=subprocess.run(['curl','-fsSL','--connect-timeout','15','--max-time','180',
                '--speed-time','40','--speed-limit','1024','--max-filesize',str(end-start+1),
                '--range',f'{start}-{end}','-D',str(headers),'-o',str(body),'-w','%{http_code}',URL],
                stdout=subprocess.PIPE,text=True)
            if r.stdout=='200':
                raise RuntimeError('服务器忽略分段请求，已停止，保留原有连续进度。')
            if r.returncode==0 and r.stdout=='206':
                ranges=re.findall(r'(?im)^content-range:\s*bytes\s+(\d+)-(\d+)/(\d+)',headers.read_text(errors='replace'))
                if ranges and tuple(map(int,ranges[-1]))==(start,end,SIZE) and body.stat().st_size==end-start+1:
                    return body.read_bytes()
        time.sleep(1+attempt)
    raise RuntimeError(f'分段 {start}-{end} 下载失败，重新运行可续传。')

if not dest.exists():
    pos=part.stat().st_size if part.exists() else 0
    if pos>SIZE or Path(str(part)+'.aria2').exists():
        raise RuntimeError('请检查文件大小或 aria2 下载状态。')
    print(f'从 {pos/2**30:.2f} GiB 继续，先测试魔搭分段支持')
    if pos<SIZE:
        probe=max(0,pos-4096)
        buf=fetch(probe,4096 if pos>=4096 else max(pos,1))
        if pos:
            with part.open('rb') as f:
                f.seek(probe)
                if buf!=f.read(): raise RuntimeError('已下载部分末尾不匹配，未写入。')
        t=time.monotonic()
        with part.open('ab',buffering=0) as f, ThreadPoolExecutor(workers) as pool:
            offsets=iter(range(pos,SIZE,block))
            queue=[pool.submit(fetch,i,block) for i in [next(offsets,None) for _ in range(workers)] if i is not None]
            while queue:
                data=queue.pop(0).result()
                if f.write(data)!=len(data): raise IOError('写入不完整，请检查磁盘。')
                n=f.tell()
                speed=(n-pos)/max(time.monotonic()-t,.001)
                print(f'{100*n/SIZE:.2f}%  {speed/2**20:.2f} MiB/s  ETA {(SIZE-n)/speed/60:.1f} min')
                i=next(offsets,None)
                if i is not None: queue.append(pool.submit(fetch,i,block))
src=dest if dest.exists() else part
print('正在检查完整权重 SHA-256')
h=hashlib.sha256()
with src.open('rb') as f:
    for chunk in iter(lambda:f.read(8*1024**2),b''): h.update(chunk)
if src.stat().st_size!=SIZE or h.hexdigest()!=SHA:
    raise RuntimeError('权重校验失败，已保留文件并停止。')
if src==part: part.replace(dest)
print('权重校验通过')
PY
export HF_HUB_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1
guard=$(mktemp -d)
trap 'rm -f "$guard/sitecustomize.py"; rm -rf "$guard/__pycache__"; rmdir "$guard"' EXIT
echo 'import sys; sys.modules["transformer_engine"] = None' > "$guard/sitecustomize.py"
export PYTHONPATH="$guard${PYTHONPATH:+:$PYTHONPATH}"
if [[ -x .env-gemma/bin/python ]] && .env-gemma/bin/python -c 'import importlib.metadata as m; assert m.version("peft")=="0.22.0" and m.version("transformers")=="5.24.1"'; then
    export PYTHON="$PWD/.env-gemma/bin/python" SKIP_INSTALL=1
fi
bash run.sh --benchmark
