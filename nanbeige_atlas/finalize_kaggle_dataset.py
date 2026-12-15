"""Finalize Kaggle dataset creation after gpuhome-nb3-30686 finishes uploading blobs to GCS."""
import json
import time
from pathlib import Path

from kagglesdk.kaggle_http_client import KaggleHttpClient

KaggleHttpClient._get_request_url = (
    lambda self, service_name, request_name: f"https://www.kaggle.com/api/v1/{service_name}/{request_name}"
)
from kaggle import api

OWNER = "xingzhiyu111"
SLUG = "name-that-llm-nanbeige-atlas-s1"


def main():
    state = json.loads(Path("/tmp/nb_atlas_upload.json").read_text())
    tokens = state["tokens"]
    assert len(tokens) == 6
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
    for tok in tokens:
        x = g["UploadFile"]()
        x.token = tok
        req.files.append(api._new_file(x))

    with api.build_kaggle_client() as client:
        for attempt in range(4):
            try:
                res = client.datasets.dataset_api_client.create_dataset(req)
                print("create_dataset:", res.status, str(res.error)[:200], flush=True)
                if res.error:
                    raise RuntimeError(f"Create dataset rejected: {res.error}")
                break
            except Exception as e:
                print("retry:", type(e).__name__, e, flush=True)
                if attempt == 3:
                    raise SystemExit(1)
                time.sleep(5)
                try:
                    st = api.dataset_status(f"{OWNER}/{SLUG}")
                    print("existing dataset:", st, flush=True)
                    break
                except Exception:
                    continue
    print("DATASET_READY", f"{OWNER}/{SLUG}", flush=True)


if __name__ == "__main__":
    main()
