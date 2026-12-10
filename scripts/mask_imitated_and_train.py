#!/usr/bin/env python3
"""POS-mask content words (VERB/NOUN/PROPN/ADJ) for imitated 200 GLM responses and train.csv.

Uses the exact masking logic from prepare_pos_mask.py (spaCy en_core_web_sm).
Run with: .venv-pos/bin/python scripts/mask_imitated_and_train.py
"""

from __future__ import annotations

import csv
import json
import sys
from collections import Counter
from pathlib import Path

import spacy

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from prepare_pos_mask import MASKS, mask  # noqa: E402

IMITATED_CSV = ROOT / "data_sources" / "glm/imitated/glm_imitated_200_jitter.csv"
TRAIN_CSV = ROOT / "train.csv"
OUT_DIR = ROOT / "artifacts" / "imitated_200_masked"


def mask_csv(nlp, src_path: Path, dst_path: Path, text_col: str) -> dict:
    with src_path.open("r", encoding="utf-8-sig", newline="") as fh:
        reader = csv.DictReader(fh)
        fieldnames = list(reader.fieldnames or [])
        rows = list(reader)

    texts = [str(r[text_col]) for r in rows]
    counts: Counter[str] = Counter()
    unchanged = 0
    out_rows = []
    for row, doc in zip(rows, nlp.pipe(texts, batch_size=64, n_process=1)):
        raw = str(row[text_col])
        masked = mask(doc, counts)
        if masked == raw:
            unchanged += 1
        rec = dict(row)
        rec["text_raw"] = raw
        rec["text_masked"] = masked
        out_rows.append(rec)

    out_fields = fieldnames + [c for c in ("text_raw", "text_masked") if c not in fieldnames]
    with dst_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=out_fields)
        writer.writeheader()
        writer.writerows(out_rows)

    return {"rows": len(out_rows), "masked_tokens": dict(counts), "unchanged_rows": unchanged}


def main() -> int:
    if not IMITATED_CSV.exists():
        raise SystemExit(f"Missing {IMITATED_CSV}")
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    nlp = spacy.load("en_core_web_sm", disable=["ner", "lemmatizer"])
    im_audit = mask_csv(nlp, IMITATED_CSV, OUT_DIR / "glm_imitated_200_masked.csv", "response")
    tr_audit = mask_csv(nlp, TRAIN_CSV, OUT_DIR / "train_masked.csv", "text")

    audit = {
        "masks": MASKS,
        "tagger": {"name": nlp.meta["name"], "version": nlp.meta["version"]},
        "imitated": im_audit,
        "train": tr_audit,
    }
    (OUT_DIR / "mask_audit.json").write_text(json.dumps(audit, indent=2))
    print(json.dumps(audit, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
