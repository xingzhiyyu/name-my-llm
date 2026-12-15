"""Run on Colab. Send selected Qwen3-Embedding-8B depth outputs directly to private ModelScope storage."""
from pathlib import Path
import sys
import hashlib
import shutil
import json
import os
import tempfile
from modelscope_hub import HubApi

REPO = 'omoom0/ntl-qwen8b-embed-depth-200k-1214'


def digest(p: Path) -> str:
    with p.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def ensure_private_repo(api: HubApi, repo: str):
    try:
        info = api.get_repo(repo, 'model')
    except Exception:
        api.create_repo(repo, repo_type='model', visibility=1)
        info = api.get_repo(repo, 'model')
    assert info.private and info.visibility == 1 and info.id == repo, (info.private, info.visibility, info.id)


def save():
    token = sys.stdin.readline().strip()
    assert token, 'Empty ModelScope token'
    api = HubApi(token=token, endpoint='https://modelscope.cn')
    ensure_private_repo(api, REPO)
    os.chdir('/content')
    src = Path('qwen_embed_depth_run')
    assert src.is_dir(), 'Missing qwen_embed_depth_run'
    include_resume = '--include-resume' in sys.argv
    with tempfile.TemporaryDirectory(dir='/content') as d:
        dst = Path(d)
        for stage in ['best_s1', 'best_s2', 'final_s2']:
            if (src / stage / 'metrics.json').exists():
                shutil.copytree(src / stage, dst / stage, copy_function=os.link)
        candidates = [
            *src.glob('s?_*.npz'),
            src / 'metrics.jsonl',
            src / 'settings.json',
            src / 'done.json',
            src / 'step.txt',
            Path('train.log'),
            Path('train.py'),
            Path('model.py'),
            Path('data.py'),
        ]
        if include_resume and (src / 'resume.pt').exists():
            candidates.append(src / 'resume.pt')
        for p in candidates:
            if p.exists():
                if p.suffix == '.pt':
                    try:
                        os.link(p, dst / p.name)
                    except OSError:
                        shutil.copy2(p, dst / p.name)
                else:
                    shutil.copy2(p, dst / p.name)
        meta = []
        if (dst / 'metrics.jsonl').exists():
            meta = [json.loads(x) for x in (dst / 'metrics.jsonl').read_text().splitlines() if x.strip()]
            print('SCORES', [(r['name'], round(r['balanced_accuracy'], 5), round(r.get('blend50_ba', r['balanced_accuracy']), 5)) for r in meta], flush=True)
            for s in {r['name'][:2] for r in meta}:
                key_fn = (lambda r: (r['balanced_accuracy'], -r['loss'])) if s == 's1' else (lambda r: (r.get('blend50_ba', r['balanced_accuracy']), -r.get('blend50_loss', r['loss'])))
                best = max((r for r in meta if r['name'].startswith(s)), key=key_fn)
                assert json.loads((dst / ('best_' + s) / 'metrics.json').read_text())['name'] == best['name']
        manifest = {
            str(p.relative_to(dst)): dict(size=p.stat().st_size, sha256=digest(p))
            for p in dst.rglob('*') if p.is_file()
        }
        (dst / 'manifest.json').write_text(json.dumps(manifest, indent=2))
        label = meta[-1]['name'] if meta else ((src / 'step.txt').read_text().strip() if (src / 'step.txt').exists() else 'init')
        api.upload_folder(
            REPO, 'model', dst, path_in_repo='',
            commit_message=f'Qwen8B-Embed depth sync {label}',
            max_workers=3, disable_tqdm=True,
        )
        files = {f.path: f for f in api.list_repo_files(REPO, 'model', recursive=True)}
        for k, v in manifest.items():
            assert k in files and files[k].size == v['size'], k
            if files[k].sha256:
                assert files[k].sha256 == v['sha256'], k
        print('VERIFIED', REPO, len(manifest), 'hashes', sum(bool(files[k].sha256) for k in manifest), flush=True)


if __name__ == '__main__':
    try:
        save()
    except Exception as e:
        import traceback
        traceback.print_tb(e.__traceback__, limit=5)
        print(type(e).__name__, str(e)[:160] if isinstance(e, AssertionError) else 'cloud save failed')
        sys.exit(1)
