#!/usr/bin/env python3
"""Build data_sources/prompts/batches/ntl_prompts_520_919.csv from the three new-question sources.

Sources (all 400 new questions, ids 520-919):
  - ~/Documents/MiniMax/name-that-llm/prompts_new_100.csv   -> ids p520-p619
  - ~/Documents/MiniMax/name-that-llm/prompts_new_200.csv   -> ids p620-p819
  - data_sources/prompts/batches/ntl_prompts_520_619.csv                    -> ids 820-919

Output uses the same three columns as the earlier batches:
    prompt_id,target_length,prompt
prompt_id is the plain integer 520-919 (the p prefix is stripped) so the file can
be concatenated with the earlier batches 1-519. target_length is parsed from the
word-count instruction already embedded in each prompt (range -> midpoint).
"""

from __future__ import annotations

import csv
import re
from pathlib import Path

REPO = Path("/Users/xingzhiyu/Documents/name-llm")
SOURCES = [
    (Path.home() / "Documents/MiniMax/name-that-llm/prompts_new_100.csv", 520, 100),
    (Path.home() / "Documents/MiniMax/name-that-llm/prompts_new_200.csv", 620, 200),
    (REPO / "data_sources/prompts/batches/ntl_prompts_520_619.csv", 820, 100),
]
OUTPUT_CSV = REPO / "data_sources/prompts/batches/ntl_prompts_520_919.csv"

WORD_RANGE = re.compile(r"(\d{2,3})\s*(?:-|–|—|to)\s*(\d{2,3})\s*words", re.I)
WORD_SINGLE = re.compile(r"(?:about|roughly|approximately|around)?\s*(\d{2,3})\s*words", re.I)


def parse_target_length(prompt: str) -> int | None:
    m = WORD_RANGE.search(prompt)
    if m:
        lo, hi = int(m.group(1)), int(m.group(2))
        return int(round((lo + hi) / 2))
    m = WORD_SINGLE.search(prompt)
    if m:
        return int(m.group(1))
    return None


def main() -> None:
    rows: list[tuple[int, int, str]] = []
    for path, first_id, expected in SOURCES:
        with open(path, encoding="utf-8-sig", newline="") as fh:
            items = list(csv.DictReader(fh))
        assert len(items) == expected, f"{path}: expected {expected} rows, got {len(items)}"
        for offset, item in enumerate(items):
            prompt = (item.get("prompt") or item.get("prompt_text") or "").strip()
            assert prompt, f"{path}: empty prompt at row {offset + 2}"
            target = parse_target_length(prompt)
            assert target is not None, f"{path}: no word instruction in {prompt[:80]!r}"
            rows.append((first_id + offset, target, prompt))

    ids = [row[0] for row in rows]
    assert len(rows) == 400, len(rows)
    assert ids == list(range(520, 920)), (ids[:3], ids[-3:])
    assert len({row[2] for row in rows}) == 400, "duplicate prompt text"

    with open(OUTPUT_CSV, "w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["prompt_id", "target_length", "prompt"])
        for prompt_id, target, prompt in rows:
            writer.writerow([prompt_id, target, prompt])

    lengths = [row[1] for row in rows]
    print(f"Wrote {len(rows)} prompts to {OUTPUT_CSV}")
    print(
        f"target_length: min {min(lengths)} max {max(lengths)} "
        f"mean {sum(lengths) / len(lengths):.1f}"
    )


if __name__ == "__main__":
    main()
