"""Prepare matched raw and POS-masked Claude-family vs GLM training data."""
import argparse
import json
import re
from pathlib import Path

import pandas as pd

GLM = ["glm-5.3", "glm-5.3-flash"]
CLAUDE = ["claude-fable-5", "claude-opus-5", "claude-opus-4-8",
          "claude-opus-4-6", "claude-sonnet-5"]


def text_key(text):
    return " ".join(re.findall(r"\w+", text.casefold()))


def family(frame):
    frame = frame[frame.model.isin(GLM + CLAUDE)].copy()
    return frame.assign(source_model=frame.model,
                        model=frame.model.map({**dict.fromkeys(GLM, "glm"),
                                               **dict.fromkeys(CLAUDE, "claude")}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--per-family", type=int, default=17600)
    args = parser.parse_args()
    official = pd.read_csv("artifacts/mlp/train_split.csv", dtype={"id": str})
    validation = pd.read_csv("artifacts/mlp/validation_split.csv", dtype={"id": str})
    pool = pd.read_parquet("data_sources/open_pool_v18/ntl_open_pool.parquet",
                           columns=["id", "model", "prompt_canon", "text"])
    pool = pool[pool.model.isin(GLM + CLAUDE)].dropna().copy()
    pool["key"] = pool.text.map(text_key)
    known = set(pd.concat([official.text, validation.text]).map(text_key))
    pool = pool[~pool.key.isin(known)]
    conflicting = pool.groupby("key").model.transform("nunique") > 1
    pool = pool[~conflicting].sample(frac=1, random_state=53)
    pool = pool.drop_duplicates("key").drop_duplicates(["prompt_canon", "model"])
    caps = {**dict.fromkeys(GLM, args.per_family // len(GLM)),
            **dict.fromkeys(CLAUDE, args.per_family // len(CLAUDE))}
    chosen = pd.concat([pool[pool.model == label].head(cap) for label, cap in caps.items()])
    counts = chosen.model.value_counts().to_dict()
    if counts != caps:
        raise ValueError(f"Insufficient deduplicated examples: {counts}")
    selected = family(chosen.rename(columns={"prompt_canon": "prompt_id"}))
    train = selected.sample(frac=1, random_state=53)
    test = family(validation)
    args.output.mkdir(parents=True, exist_ok=True)
    columns = ["id", "prompt_id", "text", "model", "source_model"]
    train[columns].to_csv(args.output / "train_split.csv", index=False)
    test[columns].to_csv(args.output / "validation_split.csv", index=False)
    (args.output / "pool_audit.json").write_text(json.dumps({
        "training_counts": counts, "training_family_counts": train.model.value_counts().to_dict(),
        "validation_family_counts": test.model.value_counts().to_dict(),
        "pool_unique_prompts": train.prompt_id.nunique(),
    }, indent=2))
    print(counts, flush=True)


if __name__ == "__main__":
    main()
