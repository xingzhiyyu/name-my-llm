"""Run on Colab. Send DebMark Large outputs directly to private ModelScope storage."""
from pathlib import Path
import hashlib
import json
import os
import shutil
import sys
import tempfile
from modelscope_hub import HubApi

REPO = 'omoom0/ntl-debmark-large-200k-1215'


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


def link_or_copy(src: Path, dst: Path):
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def save():
    token = sys.stdin.readline().strip()
    assert token, 'Empty ModelScope token'
    api = HubApi(token=token, endpoint='https://modelscope.cn')
    ensure_private_repo(api, REPO)

    root = Path('/content/debmark_large_dsw')
    src = root / 'run'
    assert src.is_dir(), 'Missing /content/debmark_large_dsw/run'
    include_resume = '--include-resume' in sys.argv

    with tempfile.TemporaryDirectory(dir='/content') as d:
        dst = Path(d)
        for stage in ['best_s1', 'best_s2']:
            w = src / f'{stage}.safetensors'
            m = src / f'{stage}.json'
            if w.exists():
                link_or_copy(w, dst / w.name)
            if m.exists():
                shutil.copy2(m, dst / m.name)

        candidates = [
            *src.glob('s?_*.npz'),
            src / 'metrics.jsonl',
            src / 'settings.json',
            src / 'progress.json',
            src / 'done.json',
            root / 'train.log',
            root / 'encode.log',
            root / 'launch.log',
            root / 'train.py',
            root / 'model.py',
            root / 'dataset.py',
            root / 'marks.py',
            root / 'predict.py',
            root / 'SHA256SUMS',
        ]
        if include_resume and (src / 'resume.pt').exists():
            candidates.append(src / 'resume.pt')

        for p in candidates:
            if p.exists():
                if p.suffix in ('.pt', '.safetensors'):
                    link_or_copy(p, dst / p.name)
                else:
                    shutil.copy2(p, dst / p.name)

        meta = []
        if (dst / 'metrics.jsonl').exists():
            meta = [json.loads(x) for x in (dst / 'metrics.jsonl').read_text().splitlines() if x.strip()]
            print(
                'SCORES',
                [(r['name'], round(r['mixed']['ba'], 5), round(r['plain']['ba'], 5), round(r['mixed']['loss'], 4)) for r in meta],
                flush=True,
            )
            for s in {r['name'][:2] for r in meta}:
                best = max((r for r in meta if r['name'].startswith(s)), key=lambda r: (r['mixed']['ba'], -r['mixed']['loss']))
                best_json = dst / f'best_{s}.json'
                if best_json.exists():
                    assert json.loads(best_json.read_text())['name'] == best['name']

        manifest = {
            str(p.relative_to(dst)): dict(size=p.stat().st_size, sha256=digest(p))
            for p in dst.rglob('*') if p.is_file()
        }
        (dst / 'manifest.json').write_text(json.dumps(manifest, indent=2))

        if meta:
            label = meta[-1]['name']
        elif (src / 'progress.json').exists():
            prog = json.loads((src / 'progress.json').read_text())
            label = f"s{prog['stage']}_step{prog['step']}"
        else:
            label = 'init'

        api.upload_folder(
            REPO, 'model', dst, path_in_repo='',
            commit_message=f'DebMark Large T4 sync {label}',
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
