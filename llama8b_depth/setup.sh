#!/bin/bash
set -eu
cd /content
mkdir -p deps mshub
python -m pip install -q -t deps --no-deps -r requirements.txt
python -m pip install -q --target mshub modelscope-hub==0.7.3
export PYTHONPATH=/content/deps
export HF_HUB_DISABLE_XET=1 HF_HUB_DOWNLOAD_TIMEOUT=180
python -u - <<'PY'
from huggingface_hub import snapshot_download
from transformers import LlamaModel
import peft
snapshot_download(
    'unsloth/Meta-Llama-3.1-8B',
    local_dir='/content/llama',
    allow_patterns=['*.json', '*.safetensors'],
    max_workers=4,
)
print('BASE_READY')
PY
