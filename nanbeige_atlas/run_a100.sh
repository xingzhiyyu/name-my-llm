#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
exec 9>.train.lock
flock -n 9 || { echo 'Another training run is active'; exit 1; }
export BASE_PRECISION=bf16 ATLAS_WIDE=1 MICRO=16 TOKEN_BUDGET=${TOKEN_BUDGET:-4096}
export RAYON_NUM_THREADS=6 OMP_NUM_THREADS=3 USE_TF=0 USE_FLAX=0
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1 HF_HUB_DISABLE_PROGRESS_BARS=1
if [[ -s metrics.json && -s adapter_12500.pt ]]; then echo 'Already complete'; exit 0; fi
grep -qx BASE_READY base.log
nvidia-smi -L | grep A100
echo $$ > train.pid
python -u test_bf16.py
if [[ ! -f data.ready ]]; then
  python -u prepare.py
  touch data.ready
fi
exec python -u train.py
