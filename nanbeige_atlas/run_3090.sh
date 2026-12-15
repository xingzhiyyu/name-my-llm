#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
exec 9>.gpu.lock
flock -n 9 || { echo 'Another GPU run holds the lock'; exit 1; }
export BASE_PRECISION=bf16 MICRO=16 TOKEN_BUDGET=${TOKEN_BUDGET:-3136}
export RAYON_NUM_THREADS=16 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
export PYTORCH_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1
export HF_HUB_DISABLE_PROGRESS_BARS=1
if [[ -s metrics.json && -s adapter_12500.pt ]]; then echo 'Already finished'; exit 0; fi
if [[ ! -s pool.npz || ! -s val.npz || ! -s cal.npz ]]; then
  env/bin/python -u prepare.py
fi
exec env/bin/python -u train.py
