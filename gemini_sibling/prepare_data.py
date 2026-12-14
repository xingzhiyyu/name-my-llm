"""Export leak-checked Gemini-Flash (3.6 / 3.7 / 3.8) datasets for Class-Tagged Sibling LM training."""
import hashlib
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "artifacts/modernbert_large"
OUT = ROOT / "artifacts/gemini_sibling/data"
CLASSES = ["gemini-3.6-flash", "gemini-3.7-flash", "gemini-3.8-flash"]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    pool = pd.read_parquet(SRC / "open_pool_clean_200k.parquet")
    tr = pd.read_parquet(SRC / "official_train_2159.parquet")
    va = pd.read_parquet(SRC / "official_val_540.parquet")

    gp = pool[pool.model.isin(CLASSES)][["id", "text", "model", "prompt_canon", "source_dataset"]].copy()
    gt = tr[tr.model.isin(CLASSES)][["id", "text", "model", "prompt_id"]].copy()
    gv = va[va.model.isin(CLASSES)][["id", "text", "model", "prompt_id"]].copy()

    # Strict zero-leak checks
    assert len(set(gp.text) & set(gv.text)) == 0, "Pool overlaps official val540 text!"
    assert len(set(gt.text) & set(gv.text)) == 0, "Official train overlaps val540 text!"
    assert len(set(gt.prompt_id) & set(gv.prompt_id)) == 0, "Official train/val prompt_id overlap!"
    assert sorted(gp.model.unique()) == CLASSES
    assert sorted(gt.model.unique()) == CLASSES
    assert sorted(gv.model.unique()) == CLASSES

    p_pool = OUT / "gemini_pool.parquet"
    p_tr = OUT / "gemini_official_train.parquet"
    p_va = OUT / "gemini_official_val.parquet"
    gp.to_parquet(p_pool, index=False)
    gt.to_parquet(p_tr, index=False)
    gv.to_parquet(p_va, index=False)

    manifest = {
        "classes": CLASSES,
        "counts": {
            "pool": {k: int(v) for k, v in gp.model.value_counts().sort_index().items()},
            "official_train": {k: int(v) for k, v in gt.model.value_counts().sort_index().items()},
            "official_val": {k: int(v) for k, v in gv.model.value_counts().sort_index().items()},
        },
        "sha256": {
            p_pool.name: sha256_file(p_pool),
            p_tr.name: sha256_file(p_tr),
            p_va.name: sha256_file(p_va),
        },
    }
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
