"""Resume the official BGE weight download with verified parallel HTTP ranges."""
import hashlib
import atexit
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests
from filelock import FileLock
from huggingface_hub import get_hf_file_metadata, hf_hub_url


def main():
    info = get_hf_file_metadata(hf_hub_url('BAAI/bge-m3', 'pytorch_model.bin'))
    lock_path = Path('.model_cache/.locks/models--BAAI--bge-m3') / (info.etag + '.lock')
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    lock = FileLock(str(lock_path))
    lock.acquire()
    atexit.register(lock.release)
    root = Path('.model_cache/models--BAAI--bge-m3/blobs')
    dest = root / info.etag
    partial = root / (info.etag + '.incomplete')
    if dest.exists():
        print('Weights already downloaded', flush=True)
        return
    start = partial.stat().st_size if partial.exists() else 0
    # Only reuse the sequential HTTPS prefix, never a sparse file from a failed run.
    marker = root / 'parallel_download_active'
    if marker.exists():
        start = 0
    marker.write_text(str(start))
    fd = os.open(partial, os.O_CREAT | os.O_RDWR)
    os.ftruncate(fd, info.size)
    chunk = 16 * 1024 * 1024

    def fetch(offset):
        end = min(offset + chunk, info.size) - 1
        for attempt in range(4):
            try:
                with requests.get(info.location, headers={'Range': f'bytes={offset}-{end}'},
                                  timeout=(30, 90)) as response:
                    response.raise_for_status()
                    if response.status_code != 206:
                        raise RuntimeError('Server did not honor byte range')
                    if not response.headers.get('Content-Range', '').startswith(f'bytes {offset}-{end}/'):
                        raise RuntimeError('Wrong byte range returned')
                    data = response.content
                    if len(data) != end - offset + 1:
                        raise RuntimeError('Incomplete byte range')
                    assert os.pwrite(fd, data, offset) == len(data)
                    return len(data)
            except (requests.RequestException, RuntimeError):
                if attempt == 3:
                    raise

    try:
        done = start
        with ThreadPoolExecutor(max_workers=8) as pool:
            for count in pool.map(fetch, range(start, info.size, chunk)):
                done += count
                print(f'BGE download {done / 1e6:.0f}/{info.size / 1e6:.0f} MB', flush=True)
    finally:
        os.close(fd)
    digest = hashlib.sha256()
    with partial.open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(block)
    if digest.hexdigest() != info.etag:
        raise RuntimeError('Weight checksum mismatch; do not load this file')
    partial.replace(dest)
    marker.unlink()
    print('Official weight SHA256 verified', flush=True)


if __name__ == '__main__':
    main()
