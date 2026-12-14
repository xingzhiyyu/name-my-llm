#!/usr/bin/env bash
# bash run.sh [pid-of-active-download]
set -Eeuo pipefail
cd "$(dirname "$0")"
exec 9>run.lock
flock -n 9 || { echo "A WeMM run is already active"; exit 2; }
echo "$$" > runner.pid
trap 'echo "FAILED line=$LINENO" > state' ERR
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=6 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
if [[ -n "${1:-}" ]] && [[ ! -e verified ]]; then
    echo DOWNLOADING > state
    tail --pid="$1" -f /dev/null
fi
if [[ ! -e verified ]]; then
    echo RESUMING_DOWNLOAD > state
    python -u download.py >> download.log 2>&1
fi
test "$(cat verified)" = b6d5dff9e632973991f1d0cbfcfd26c42ffd66fbb8ebd6f852aece08e9794fa4
test "$(stat -c %s base/model.safetensors)" = 18815757458
if [[ ! -e encoded.pt ]]; then
    echo PREPARING > state
    python -u prepare.py >> prepare.log 2>&1
fi
if [[ ! -e run/quant.json ]]; then
    echo CHECKING_INT8 > state
    python -u quant_check.py >> quant.log 2>&1 || echo 'initial quantization check failed, see quant.log'
fi
if [[ ! -e run/done.json ]]; then
    echo TRAINING > state
    python -u train.py --tokens "${TOKENS:-2048}" >> train.log 2>&1
fi
echo EVALUATING > state
for adapter in best_s1 best_s2; do
    if [[ ! -e "run/$adapter/quant.json" ]]; then
        python -u quant_check.py --adapter "$adapter" >> quant.log 2>&1
    fi
done
echo DONE > state
