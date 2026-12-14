"""Download the identical ModelScope weights in verified byte ranges. Resume interrupted downloads."""
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import hashlib
import os
import time
import requests

URL = 'https://www.modelscope.cn/models/tencent-community/WeMM-Embedding-9B/resolve/master/model.safetensors'
SHA = 'b6d5dff9e632973991f1d0cbfcfd26c42ffd66fbb8ebd6f852aece08e9794fa4'
N = 18815757458
MIB = 2**20
PATH = Path('base/model.safetensors')
JOURNAL = Path('download.parts')


def fetch(bounds):
    a, b = bounds
    for attempt in range(6):
        try:
            with requests.get(URL, headers={'Range': f'bytes={a}-{b-1}', 'Accept-Encoding': 'identity'},
                              stream=True, timeout=(15, 35)) as r:
                if r.status_code != 206 or r.headers['Content-Range'] != f'bytes {a}-{b-1}/{N}':
                    raise ValueError(f'unexpected HTTP {r.status_code}')
                with PATH.open('r+b') as f:
                    f.seek(a)
                    for chunk in r.iter_content(MIB):
                        assert f.tell()+len(chunk) <= b
                        f.write(chunk)
                    if f.tell() != b:
                        raise ValueError('incomplete range')
            return a, b
        except (OSError, ValueError, KeyError) as e:
            print('range retry', a, attempt, type(e).__name__)
    raise RuntimeError(f'download failed at offset {a}')


def main():
    done = set()
    if PATH.exists():
        control = PATH.with_suffix('.safetensors.aria2')
        if control.exists():
            buf = control.read_bytes()
            if (int.from_bytes(buf[10:14], 'big') == MIB and int.from_bytes(buf[14:22], 'big') == N
                    and int.from_bytes(buf[30:34], 'big') == (N+8*MIB-1)//(8*MIB)):
                done.update(i for i in range((N+MIB-1)//MIB) if buf[34+i//8] & (128 >> (i%8)))
        if JOURNAL.exists():
            for line in JOURNAL.read_text().splitlines():
                a, b = map(int, line.split())
                done.update(range(a//MIB, (b+MIB-1)//MIB))
    PATH.touch()
    os.truncate(PATH, N)
    ranges = []
    for i in range(0, (N+MIB-1)//MIB, 16):
        a, b = i*MIB, min(N, (i+16)*MIB)
        if not all(j in done for j in range(i, (b+MIB-1)//MIB)):
            ranges.append((a,b))
    left = sum(b-a for a,b in ranges)
    print('remaining MiB', left/MIB)
    t = time.monotonic()
    written = 0
    with JOURNAL.open('a') as log, ThreadPoolExecutor(16) as pool:
        jobs = [pool.submit(fetch, r) for r in ranges]
        for i, job in enumerate(as_completed(jobs), 1):
            a, b = job.result()
            print(a, b, file=log, flush=True)
            written += b-a
            if i%16 == 0 or i == len(jobs):
                print(f'{i}/{len(jobs)} remaining={(left-written)/MIB:.0f} MiB speed={written/MIB/(time.monotonic()-t):.1f} MiB/s')
    with PATH.open('rb') as f:
        assert hashlib.file_digest(f,'sha256').hexdigest() == SHA
    Path('verified').write_text(SHA)
    print('WEIGHTS VERIFIED')


if __name__ == '__main__':
    main()
