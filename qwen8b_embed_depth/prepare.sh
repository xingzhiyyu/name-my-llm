#!/bin/bash
set -eu
cd "$(dirname "$0")"
session=${1:-ntl-q8embed-depth}
colab status -s "$session"
for file in requirements.txt setup.sh data.py model.py train.py test_model.py verify_checkpoint.py cloud_save.py; do
  colab upload -s "$session" "$file" "/content/$file"
done
colab exec -s "$session" --timeout 90 <<'PY'
import subprocess
print(subprocess.Popen(['bash', 'setup.sh'], cwd='/content',
      stdout=open('/content/base.log', 'w'), stderr=subprocess.STDOUT, start_new_session=True).pid)
PY
for file in ../artifacts/modernbert_large/{clean_200k_report.json,official_train_2159.parquet,official_val_540.parquet,open_pool_clean_200k.parquet}; do
  colab upload -s "$session" "$file" "/content/${file##*/}"
done
