#!/usr/bin/env bash
set -euo pipefail
[[ -f run.sh ]] || cd /mnt/workspace/gemma4_12b_a10
export HF_HUB_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1
guard=$(mktemp -d)
trap 'rm -f "$guard/sitecustomize.py"; rm -rf "$guard/__pycache__"; rmdir "$guard"' EXIT
echo 'import sys; sys.modules["transformer_engine"] = None' > "$guard/sitecustomize.py"
export PYTHONPATH="$guard${PYTHONPATH:+:$PYTHONPATH}"
if [[ -x .env-gemma/bin/python ]] && .env-gemma/bin/python -c 'import importlib.metadata as m; assert m.version("peft")=="0.22.0" and m.version("transformers")=="5.24.1"'; then
    export PYTHON="$PWD/.env-gemma/bin/python" SKIP_INSTALL=1
fi
bash run.sh "$@"
