#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
sha256sum -c SHA256SUMS
echo 'Package checksums OK'
if [[ ${1:-} == --check ]]; then exit 0; fi
py=${PYTHON:-python3}
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export PYTHONUNBUFFERED=1 USE_TF=0 TOKENIZERS_PARALLELISM=true
"$py" - <<'PY'
import sys, torch
assert sys.version_info >= (3,11), 'Requires Python 3.11+'
print('PyTorch',torch.__version__)
PY
if [[ ${SKIP_INSTALL:-0} != 1 ]]; then
    [[ -x .env-gemma/bin/python ]] || "$py" -m venv --without-pip --system-site-packages .env-gemma
    "$py" -c 'import torch; print("torch=="+torch.__version__.split("+")[0])' > .env-gemma/torch.txt
    "$py" -m pip --python .env-gemma/bin/python install --disable-pip-version-check -c .env-gemma/torch.txt -r requirements.txt
    py=.env-gemma/bin/python
fi
"$py" test_model.py
if [[ ${1:-} == --test ]]; then
    "$py" -c 'from data import load,Path; print("Rows and labels:",list(map(len,load(Path("data")))))'
    "$py" test_resume.py
    exit 0
fi
"$py" - <<'PY'
import torch
assert torch.cuda.is_available() and torch.cuda.is_bf16_supported(), 'Requires a BF16 GPU'
print(torch.cuda.get_device_name(),torch.cuda.get_device_properties(0).total_memory/2**30,'GiB')
PY
if [[ -z ${MODEL_DIR:-} ]]; then
    "$py" download_model.py
    MODEL_DIR="$PWD/model"
fi
export HF_HUB_OFFLINE=1
out=${OUT_DIR:-"$PWD/gemma_a10_run"}
mkdir -p "$out"
"$py" -u train.py --base "$MODEL_DIR" --out "$out" "$@" 2>&1 | tee -a "$out/train.log"
