#!/bin/bash
set -eu
cd /content
mkdir -p deps
python -m pip install -q -t deps --no-deps -r requirements.txt
export PYTHONPATH=/content/deps
export HF_HUB_DISABLE_XET=1 HF_HUB_DOWNLOAD_TIMEOUT=180
python -u - <<'PY'
from huggingface_hub import snapshot_download
from transformers import Qwen3Model
import peft
snapshot_download('Qwen/Qwen3-8B',local_dir='/content/qwen',allow_patterns=['*.json','*.safetensors'],max_workers=4)
print('BASE_READY')
PY
