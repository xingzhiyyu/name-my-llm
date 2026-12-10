"""Prepare unique external GLM responses and prompt-disjoint official splits."""
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data_sources"
OUT = ROOT / "artifacts/glm_two_stage"
MODELS = ["glm-5.3", "glm-5.3-flash"]


def key(text):
    return " ".join(re.findall(r"\w+", text.casefold()))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    official = [pd.read_csv(ROOT / "artifacts/mlp" / f"{name}_split.csv",
                            dtype={"id": str, "prompt_id": str})
                for name in ("train", "validation")]
    train, test = [d[d.model.isin(MODELS)].copy() for d in official]
    assert not set(train.prompt_id) & set(test.prompt_id)
    prompts = np.sort(train.prompt_id.unique())
    dev = set(np.random.default_rng(53).choice(prompts, 24, replace=False))
    train["adapt_dev"] = train.prompt_id.isin(dev)
    blocked_ids = set(test.prompt_id) | dev
    known = set(pd.concat([train.text, test.text]).map(key))
    reconstructed = pd.read_csv(DATA / "prompts/train_recon/ntl_train_prompts_150.csv", dtype={"prompt_id": str})
    blocked_prompt_text = set(reconstructed.loc[
        reconstructed.prompt_id.isin(blocked_ids), "prompt"].map(key))
    pool = pd.read_parquet(DATA / "open_pool/v18/ntl_open_pool.parquet",
                           columns=["id", "text", "model", "prompt_canon"])
    pool = pool[pool.model.isin(MODELS)].dropna(subset=["text"]).copy()
    pool_total = len(pool)
    pool = pool[~pool.prompt_canon.fillna("").map(key).isin(blocked_prompt_text)]
    pool["source"] = "open_pool"
    sources = [pool[["text", "model", "source"]]]
    removed = {}
    for f in sorted((DATA / "glm").rglob("glm*.csv"), key=lambda p: p.name):
        if f.name.endswith(".errors.csv"):
            continue
        items = pd.read_csv(f, dtype={"prompt_id": str})
        if not {"response", "model"}.issubset(items.columns):
            continue
        if f.stem in {"glm_train_default", "glm_train_low"}:
            held = items.prompt_id.isin(blocked_ids)
            removed[f.stem] = int(held.sum())
            items = items[~held]
        items = items[items.model.isin(MODELS)].rename(columns={"response": "text"})
        sources.append(items.assign(source=f.stem)[["text", "model", "source"]])
    external = pd.concat(sources, ignore_index=True).dropna(subset=["text"])
    external["key"] = external.text.map(key)
    before = len(external)
    external = external[external.key.ne("") & ~external.key.isin(known)]
    external = external[external.groupby("key").model.transform("nunique").eq(1)]
    external = external.drop_duplicates("key").drop(columns="key").reset_index(drop=True)
    external.to_csv(OUT / "external.csv", index=False)
    train.to_csv(OUT / "official_train.csv", index=False)
    test.to_csv(OUT / "official_test.csv", index=False)
    audit = {
        "raw_pool_glm_rows": pool_total, "external_after_prompt_exclusion_before_dedup": before,
        "external_after_dedup": len(external), "counts_by_source": external.source.value_counts().to_dict(),
        "counts_by_class": external.model.value_counts().to_dict(),
        "reconstructed_rows_excluded": removed,
        "official_train": len(train), "official_internal_dev": int(train.adapt_dev.sum()),
        "official_final_test": len(test),
    }
    (OUT / "data_audit.json").write_text(json.dumps(audit, indent=2))
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()
