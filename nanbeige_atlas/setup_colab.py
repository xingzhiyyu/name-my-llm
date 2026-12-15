"""Launch the pinned model download inside a dedicated Colab A100 session."""
from pathlib import Path
import subprocess, sys, os
root=Path('/content/nb3_wide')
root.mkdir(exist_ok=True)
print(subprocess.check_output(['nvidia-smi','--query-gpu=name,memory.total,memory.used','--format=csv'],text=True))
assert 'A100' in subprocess.check_output(['nvidia-smi','-L'],text=True)
job="""
set -e
mkdir -p base
for f in config.json tokenizer.json model.safetensors; do
  curl --connect-timeout 25 --retry 4 -fsSL -C - -o "base/$f" "https://huggingface.co/Nanbeige/Nanbeige4-3B-Base/resolve/8eeb73458b8e0ae66f612ef32eca7b1e47f63f47/$f"
done
echo 'd7a6ede44a91b758b5da0ece5272c740587f0e483ec5d250c451cc6c33d84ad1  base/model.safetensors' | sha256sum -c -
echo BASE_READY
"""
with (root/'base.log').open('a') as log:
    p=subprocess.Popen(['flock','-n','base.lock','bash','-c',job],cwd=root,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
print('base pid',p.pid,'Drive',Path('/content/drive/MyDrive').is_dir())
import importlib.metadata as md
for name in ['torch','transformers','accelerate','tokenizers','pandas','pyarrow']:
    print(name,md.version(name))
