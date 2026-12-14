#!/bin/bash
set -eu
cd /content
mkdir -p base
cp spm.model base/spm.model
python -m pip install -q --target deps --no-deps transformers==4.57.6 sentencepiece==0.2.3 huggingface-hub==0.36.0 tokenizers==0.22.2
PYTHONPATH=/content/deps python -u data.py >encode.log 2>&1 &
encoder=$!
python -m pip install -q --target mshub modelscope-hub==0.7.3
echo SDK_READY
wait "$encoder"
echo DATA_READY
