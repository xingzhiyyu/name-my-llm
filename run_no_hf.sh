#!/usr/bin/env bash
# Place beside run.sh, or run from the extracted training directory.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
if [[ -f "$here/run.sh" && -f "$here/download_model.py" ]]; then
    cd "$here"
elif [[ -f "$here/gemma4_12b_a10/run.sh" ]]; then
    cd "$here/gemma4_12b_a10"
fi
[[ -f run.sh && -f download_model.py ]] || { echo "Place run_no_hf.sh beside gemma4_12b_a10/run.sh"; exit 1; }
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1
export HF_HUB_DISABLE_IMPLICIT_TOKEN=1 DO_NOT_TRACK=1
if [[ -n ${PIP_MIRROR:-} ]]; then
    export PIP_INDEX_URL="$PIP_MIRROR"
fi
if [[ -n ${WHEEL_DIR:-} ]]; then
    export PIP_NO_INDEX=1 PIP_FIND_LINKS="$WHEEL_DIR"
fi
echo "Hugging Face Hub offline. Model source: ${MODEL_DIR:-ModelScope (modelscope.cn)}"
exec bash run.sh "$@"
