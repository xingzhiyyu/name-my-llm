"""Preserve layout and function words while masking selected content POS tags."""
import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import spacy

MASKS = {"VERB": "[VERB]", "NOUN": "[NOUN]", "PROPN": "[NOUN]", "ADJ": "[ADJ]"}
EXCLUDED = {"glm-5.3", "glm-5.3-flash"}


def mask(doc, counts):
    parts = []
    cursor = 0
    for token in doc:
        if token.pos_ in MASKS:
            parts.extend((doc.text[cursor:token.idx], MASKS[token.pos_]))
            counts[token.pos_] += 1
            cursor = token.idx + len(token)
    parts.append(doc.text[cursor:])
    return "".join(parts)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--splits", type=Path, default=Path("artifacts/mlp"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/deberta_pos_mask"))
    parser.add_argument("--include-glm", action="store_true")
    parser.add_argument("--processes", type=int, default=1)
    args = parser.parse_args()
    pipeline = spacy.load("en_core_web_sm", disable=["ner", "lemmatizer"])
    args.output.mkdir(parents=True, exist_ok=True)
    audit = {}
    groups = {}
    for name in ("train", "validation"):
        with (args.splits / f"{name}_split.csv").open(newline="", encoding="utf-8") as stream:
            source = csv.DictReader(stream)
            columns = source.fieldnames
            rows = [row for row in source if args.include_glm or row["model"] not in EXCLUDED]
        text = [row["text"] for row in rows]
        counts = Counter()
        examples = []
        for row, doc in zip(rows, pipeline.pipe(text, batch_size=64, n_process=args.processes)):
            masked = mask(doc, counts)
            examples.append({**row, "text": masked})
        assert len(examples) == len(rows)
        for suffix, data in [("raw", rows), ("masked", examples)]:
            with (args.output / f"{name}_{suffix}.csv").open(
                "w", newline="", encoding="utf-8"
            ) as stream:
                writer = csv.DictWriter(stream, fieldnames=columns)
                writer.writeheader()
                writer.writerows(data)
        groups[name] = {row["prompt_id"] for row in rows}
        audit[name] = {"rows": len(rows), "models": len({row["model"] for row in rows}),
                       "masked_tokens": dict(counts),
                       "unchanged_rows": sum(a == b["text"] for a, b in zip(text, examples))}
        print(name, audit[name], flush=True)
    assert groups["train"].isdisjoint(groups["validation"])
    audit["tagger"] = {"name": pipeline.meta["name"], "version": pipeline.meta["version"]}
    (args.output / "mask_audit.json").write_text(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()
