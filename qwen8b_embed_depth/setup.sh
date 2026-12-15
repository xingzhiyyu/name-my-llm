#!/bin/bash
set -eu
cd /content
mkdir -p mshub
python -m pip install -q -U torchao
python -m pip install -q --target mshub modelscope-hub==0.7.3
export HF_HUB_DISABLE_XET=1 HF_HUB_DOWNLOAD_TIMEOUT=180
python -u - <<'PY'
import torch, transformers, peft, torchao
from transformers.utils import import_utils
from huggingface_hub import snapshot_download
print('DEPS_OK', 'torch', torch.__version__, 'transformers', transformers.__version__,
      'peft', peft.__version__, 'torchao', torchao.__version__,
      'torchao_avail', import_utils.is_torchao_available(), flush=True)
assert import_utils.is_torchao_available(), 'torchao must be available to transformers/peft'
snapshot_download(
    'Qwen/Qwen3-Embedding-8B',
    local_dir='/content/qwen_embed',
    allow_patterns=['*.json', '*.safetensors', 'merges.txt'],
    max_workers=4,
)
print('BASE_READY', flush=True)
PY
