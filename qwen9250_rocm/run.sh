#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
sha256sum -c SHA256SUMS
[[ "${1:-}" != --check ]] || exit 0
export PYTHONNOUSERSITE=1 TOKENIZERS_PARALLELISM=false
py="${PYTHON:-python3}"
if [[ -z "${PYTHON:-}" && -x /opt/venv/bin/python ]]; then py=/opt/venv/bin/python; fi
"$py" - <<'PY'
import torch,sys
assert sys.version_info >= (3,10)
assert torch.version.hip and torch.cuda.is_available(), "需要预装 ROCm PyTorch 且能访问 AMD GPU 的 Linux 容器"
print("PyTorch",torch.__version__,"HIP",torch.version.hip,torch.cuda.get_device_name(0))
assert torch.cuda.is_bf16_supported(), '需要支持 BF16 的显卡'
PY
p="$py"
export PYTHONPATH="$PWD/.deps-rocm${PYTHONPATH:+:$PYTHONPATH}"
if ! "$p" -c 'import transformers,peft,accelerate; from transformers import Qwen3ForSequenceClassification; assert (transformers.__version__,peft.__version__,accelerate.__version__)==("4.57.6","0.18.1","1.12.0")' >/dev/null 2>&1; then
  "$p" -m pip install --upgrade --target .deps-rocm --no-deps -r requirements.txt
fi
"$p" -c 'import torch,peft;from transformers import Qwen3ForSequenceClassification;assert torch.version.hip and torch.cuda.is_available()'
if [[ -z "${MODEL_DIR:-}" ]]; then
  export MODEL_DIR="$PWD/Qwen3-8B"
  "$p" download.py
fi
export HF_HUB_OFFLINE=1
mkdir -p logs
"$p" -u train.py "$@" 2>&1 | tee "logs/$(date +%Y%m%d_%H%M%S).log"
