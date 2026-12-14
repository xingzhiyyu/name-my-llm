#!/bin/bash
set -eu
cd "$(dirname "$0")"
session=${1:-ntl-mark-l4}
colab status -s "$session"
for file in marks.py model.py train.py data.py smoke.py ../artifacts/modernbert_large/{clean_200k_report.json,official_train_2159.parquet,official_val_540.parquet,open_pool_clean_200k.parquet}; do
  colab upload -s "$session" "$file" "/content/${file##*/}"
done
colab exec -s "$session" --timeout 900 <<'PY'
import subprocess
from pathlib import Path
assert not Path('/content/marked_run').exists()
subprocess.run(['bash','-ec',"""cd /content
python -m pip install -q --target deps --no-deps transformers==4.57.6 sentencepiece==0.2.3 huggingface-hub==0.36.0 tokenizers==0.22.2
export PYTHONPATH=/content/deps HF_HUB_DISABLE_XET=1 USE_TF=0 HF_HUB_DOWNLOAD_TIMEOUT=180
python -c "from huggingface_hub import snapshot_download; snapshot_download('microsoft/deberta-v3-base',local_dir='base',allow_patterns=['config.json','spm.model','pytorch_model.bin','tokenizer_config.json'])"
python -u data.py >encode.log 2>&1
python -u smoke.py"""],check=True)
PY
