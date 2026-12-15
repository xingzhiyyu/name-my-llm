#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1
export USE_TF=0 USE_FLAX=0 TOKENIZERS_PARALLELISM=false PYTHONNOUSERSITE=1
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}" MKL_NUM_THREADS="${MKL_NUM_THREADS:-4}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
py="${PYTHON:-python3}"
if [[ ${DEBMARK_LOCKED:-0} != 1 ]]; then
    exec "$py" - "$@" <<'LOCK'
import fcntl,os,sys
lock=open('.run.lock','a')
try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
except BlockingIOError:sys.exit('本目录已有任务运行。')
os.set_inheritable(lock.fileno(),True)
os.environ['DEBMARK_LOCKED']='1'
os.execvp('bash',['bash','setup.sh',*sys.argv[1:]])
LOCK
fi
sha256sum -c SHA256SUMS
if [[ ${1:-} == --check ]]; then exit 0; fi
"$py" - <<'PY'
import sys,torch
print('Python',sys.version.split()[0],'PyTorch',torch.__version__)
assert (3,10)<=sys.version_info[:2]<=(3,13),'Use Python 3.10–3.13'
assert tuple(map(int,torch.__version__.split('.')[:2]))>=(2,4),'Use a PyTorch 2.4+ image'
PY
if [[ ${SKIP_INSTALL:-0} != 1 ]]; then
    key=$("$py" -c 'import sys,hashlib;print(sys.implementation.cache_tag+"-"+hashlib.sha256(open("requirements.txt","rb").read()).hexdigest()[:12])')
    deps="$PWD/.deps/$key"
    if [[ ! -f "$deps/ready" ]]; then
        mkdir -p "$deps"
        install_deps() {
            "$py" -m pip install --disable-pip-version-check --no-cache-dir --prefer-binary --upgrade --target "$deps" --timeout 80 --retries 2 -r requirements.txt "$@"
        }
        install_deps || install_deps -i https://mirrors.aliyun.com/pypi/simple/
        touch "$deps/ready"
    fi
    export PYTHONPATH="$deps${PYTHONPATH:+:$PYTHONPATH}"
fi
if [[ ${1:-} == --download ]]; then "$py" fetch.py; exit; fi
if [[ ${1:-} == --predict ]]; then shift; exec "$py" -u predict.py "$@"; fi
exec "$py" -u train.py "$@"
