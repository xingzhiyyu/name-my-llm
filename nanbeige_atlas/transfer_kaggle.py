"""Direct remote upload of Nanbeige4-3B ATLAS bundle from gpuhome-nb3-30686 -> GCS -> Kaggle (zero local traffic)."""
import json
import subprocess
import time
from pathlib import Path

from kagglesdk.kaggle_http_client import KaggleHttpClient

KaggleHttpClient._get_request_url = (
    lambda self, service_name, request_name: f"https://www.kaggle.com/api/v1/{service_name}/{request_name}"
)
from kaggle import api

OWNER = "xingzhiyu111"
SLUG = "name-that-llm-nanbeige-atlas-s1"
HOST = "gpuhome-nb3-30686"
REMOTE_DIR = "/root/rivermind-data/nb3_atlas/kaggle_bundle"

FILES = [
    ("config.json", 639),
    ("tokenizer.json", 9840344),
    ("atlas_config.json", 682),
    ("oof_all.parquet", 410635),
    ("atlas_trainable.safetensors", 125221360),
    ("model.safetensors", 7867308040),
]

REMOTE_UPLOADER = r'''
import os, sys, time, urllib.error, urllib.request as u
from pathlib import Path

root = Path(remote_dir)
chunk_bytes = 32 * 1024 * 1024

for name, expected_size, url in tasks:
    p = root / name
    n = p.stat().st_size
    assert n == expected_size, (name, n, expected_size)
    pos = 0
    t0 = time.monotonic()
    with p.open("rb") as f:
        while pos < n:
            for attempt in range(8):
                try:
                    f.seek(pos)
                    buf = f.read(chunk_bytes)
                    req = u.Request(
                        url,
                        data=buf,
                        method="PUT",
                        headers={
                            "Content-Range": f"bytes {pos}-{pos + len(buf) - 1}/{n}",
                            "Content-Type": "application/octet-stream",
                        },
                    )
                    try:
                        with u.urlopen(req, timeout=180) as r:
                            assert r.status in (200, 201), r.status
                        pos = n
                    except urllib.error.HTTPError as e:
                        if e.code != 308:
                            raise
                        rng = e.headers.get("Range", "")
                        assert "-" in rng, rng
                        end = int(rng.split("-")[-1]) + 1
                        assert pos < end <= n, (pos, end, n)
                        pos = end
                    if pos == n or pos % (512 * 1024 * 1024) == 0:
                        mb = pos / 1048576
                        rate = mb / max(0.1, time.monotonic() - t0)
                        print(f"uploaded {name} {pos}/{n} ({mb:.1f}MB, {rate:.1f}MB/s)", flush=True)
                    break
                except Exception as e:
                    print(f"upload retry {name} pos={pos} {type(e).__name__} {getattr(e, 'code', '')}", flush=True)
                    time.sleep(min(15, 2 + attempt * 2))
            else:
                raise RuntimeError(f"upload failed for {name} at {pos}")
print("TRANSFER_OK", flush=True)
'''


def main():
    g = api._upload_blob.__globals__
    req = g["ApiCreateDatasetRequest"]()
    req.title = "Name That LLM Nanbeige ATLAS S1"
    req.slug = SLUG
    req.owner_slug = OWNER
    req.license_name = "CC-BY-SA-4.0"
    req.description = (
        "Nanbeige4-3B-Base + 18-way conditional LM ATLAS adapter (step 12500 on clean 200k Open Pool) "
        "+ 2,699-row zero-leakage calibration archive (oof_all.parquet)."
    )
    req.is_private = True
    req.files = []
    tasks = []

    with api.build_kaggle_client() as client:
        for name, size in FILES:
            r = g["ApiStartBlobUploadRequest"]()
            r.type = g["ApiBlobType"].DATASET
            r.name = name
            r.content_length = size
            r.last_modified_epoch_seconds = int(time.time())
            res = client.blobs.blob_api_client.start_blob_upload(r)
            x = g["UploadFile"]()
            x.token = res.token
            req.files.append(api._new_file(x))
            upload_url = res.create_url.replace(
                "https://www.googleapis.com/upload/storage/",
                "https://storage.googleapis.com/upload/storage/",
            )
            tasks.append((name, size, upload_url))

    src = f"remote_dir, tasks = {repr((REMOTE_DIR, tasks))}\n" + REMOTE_UPLOADER
    p = subprocess.Popen(
        [
            "ssh",
            "-F",
            str(Path.home() / ".ssh/cindy.conf"),
            "-o",
            "BatchMode=yes",
            HOST,
            "/root/rivermind-data/nb3_atlas/env/bin/python -u -",
        ],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    p.stdin.write(src)
    p.stdin.close()
    ok = False
    for line in p.stdout:
        print(line.rstrip(), flush=True)
        if line.strip() == "TRANSFER_OK":
            ok = True
    rc = p.wait()
    assert rc == 0 and ok, (rc, ok)

    with api.build_kaggle_client() as client:
        for attempt in range(4):
            try:
                res = client.datasets.dataset_api_client.create_dataset(req)
                print("create_dataset:", res.status, str(res.error)[:200], flush=True)
                if res.error:
                    raise RuntimeError(f"Create dataset rejected: {res.error}")
                break
            except Exception as e:
                print("dataset creation retry:", type(e).__name__, e, flush=True)
                if attempt == 3:
                    raise SystemExit(1)
                time.sleep(5)
                try:
                    state = api.dataset_status(f"{OWNER}/{SLUG}")
                    print("existing dataset:", state, flush=True)
                    break
                except Exception:
                    continue


if __name__ == "__main__":
    main()
