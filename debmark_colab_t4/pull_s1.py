"""Run on Colab. Download Stage 1 outputs and exact code from ModelScope private repo."""
from pathlib import Path
import hashlib
import json
import os
import shutil
import sys
from modelscope_hub import HubApi

REPO = 'omoom0/ntl-debmark-large-200k-1215'


def digest(p: Path) -> str:
    with p.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def main():
    token = sys.stdin.readline().strip()
    assert token, 'Empty ModelScope token'
    api = HubApi(token=token, endpoint='https://modelscope.cn')

    root = Path('/content/debmark_large_dsw')
    out = root / 'run'
    out.mkdir(parents=True, exist_ok=True)
    tmp_dir = Path('/content/pull_tmp')
    tmp_dir.mkdir(parents=True, exist_ok=True)

    manifest_path = api.download_file(REPO, 'model', 'manifest.json', local_dir=tmp_dir, force=True)
    manifest = json.loads(Path(manifest_path).read_text())

    root_files = {'train.py', 'predict.py', 'SHA256SUMS'}
    run_files = {
        k for k in manifest
        if k in {'best_s1.safetensors', 'best_s1.json', 'metrics.jsonl', 'settings.json'}
        or (k.startswith('s1_') and k.endswith('.npz'))
    }
    needed = sorted(root_files | run_files)
    for rel in needed:
        meta = manifest[rel]
        dl = Path(api.download_file(
            REPO, 'model', rel, local_dir=tmp_dir, force=True,
            expected_sha256=meta['sha256'], file_size=meta['size'],
        ))
        target = (root / rel) if rel in root_files else (out / rel)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(dl, target)
        assert digest(target) == meta['sha256'], f'SHA mismatch: {rel}'
        print('PULLED', rel, meta['size'], flush=True)

    shutil.rmtree(tmp_dir, ignore_errors=True)
    print('PULL_S1_OK', len(needed), flush=True)


if __name__ == '__main__':
    main()
