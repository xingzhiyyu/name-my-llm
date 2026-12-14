"""Download a verified warm start directly to the Colab VM."""
import hashlib
import sys
from pathlib import Path
from modelscope_hub import HubApi

repo='omoom0/ntl-deberta-marked-200k-1213'
api=HubApi(token=sys.stdin.readline().strip(),endpoint='https://modelscope.cn')
files={f.path:f for f in api.list_repo_files(repo,'model') if f.path.startswith('best_s1/')}
assert files['best_s1/model.safetensors'].sha256=='429548e94dd096097faf9e3498599873909ced328127c13c300671b9cbd4d731'
api.download_repo(repo,'model',local_dir='/content/parent',allow_patterns=list(files),max_workers=3)
for key,f in files.items():
    with (Path('/content/parent')/key).open('rb') as stream:
        assert hashlib.file_digest(stream,'sha256').hexdigest()==f.sha256,key
assert Path('parent/best_s1/spm.model').read_bytes()==Path('base/spm.model').read_bytes()
print('PARENT_VERIFIED')
