#!/usr/bin/env python3
"""How close are pool / self-made texts to the official GLM rows?

Measures three things against the 300 official glm-5.3 / glm-5.3-flash rows in
``train.csv``:

1. surface style (length, punctuation, type-token ratio, markdown/newlines)
2. domain separability: can a classifier tell official rows from pool rows, and
   official from self-made rows?  Lower AUC means closer.
3. nearest-neighbour similarity: max char-ngram cosine from each dataset to the
   official rows.

Outputs ``artifacts/official_similarity/``.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.metrics.pairwise import cosine_similarity

ROOT = Path(__file__).resolve().parent
GLM = ("glm-5.3", "glm-5.3-flash")


def load() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    official = pd.read_csv(ROOT / "train.csv")
    official = official[official["model"].isin(GLM)].copy()
    official["label"] = (official["model"] == "glm-5.3-flash").astype(int)

    new = pd.read_csv(ROOT / "data_sources" / "glm/glm_all_prompts.csv").rename(columns={"response": "text"})
    new["label"] = (new["model"] == "glm-5.3-flash").astype(int)

    pool = pd.read_parquet(
        ROOT / "data_sources" / "open_pool/v18" / "ntl_open_pool.parquet",
        columns=["text", "model", "prompt_canon"],
    )
    pool = pool[pool["model"].isin(GLM)].drop_duplicates(subset=["text"])
    pool["label"] = (pool["model"] == "glm-5.3-flash").astype(int)
    pool = (
        pool.sample(frac=1, random_state=42)
        .groupby(["prompt_canon", "model"], group_keys=False)
        .head(4)
        .sort_index()
    )
    return official, pool, new


def style(frame: pd.DataFrame) -> dict:
    rows = []
    for text in frame["text"]:
        words = text.split()
        rows.append(
            {
                "words": len(words),
                "em_dash_per_1k": text.count("—") / len(text) * 1000,
                "semicolon_per_1k": text.count(";") / len(text) * 1000,
                "colon_per_1k": text.count(":") / len(text) * 1000,
                "type_token_ratio": len(set(words)) / max(1, len(words)),
                "markdown": 1.0 if re.search(r"(?m)^#{1,6}\s|^\s*[-*+]\s|\*\*", text) else 0.0,
                "newline": 1.0 if "\n" in text else 0.0,
                "digits_per_1k": sum(c.isdigit() for c in text) / len(text) * 1000,
            }
        )
    return {k: round(float(v), 3) for k, v in pd.DataFrame(rows).mean().items()}


def domain_auc(a: pd.DataFrame, b: pd.DataFrame, seeds: int = 5, n: int = 300) -> dict:
    aucs, accs = [], []
    for seed in range(seeds):
        rng = np.random.default_rng(seed)
        left = a.sample(n=min(len(a), n), random_state=seed)
        right = b.sample(n=min(len(b), n), random_state=seed)
        texts = pd.concat([left["text"], right["text"]]).to_numpy()
        labels = np.r_[np.zeros(len(left)), np.ones(len(right))]
        order = rng.permutation(len(texts))
        cut = int(0.8 * len(texts))
        train, test = order[:cut], order[cut:]
        vectorizer = TfidfVectorizer(
            analyzer="char_wb", ngram_range=(2, 5), min_df=2,
            max_features=50_000, sublinear_tf=True,
        )
        x_train = vectorizer.fit_transform(texts[train])
        x_test = vectorizer.transform(texts[test])
        model = LogisticRegression(C=1, max_iter=3_000, class_weight="balanced")
        model.fit(x_train, labels[train])
        proba = model.predict_proba(x_test)[:, 1]
        aucs.append(float(roc_auc_score(labels[test], proba)))
        accs.append(float(((proba >= 0.5) == labels[test]).mean()))
    return {"auc": round(float(np.mean(aucs)), 3), "accuracy": round(float(np.mean(accs)), 3)}


def nearest_official(official: pd.DataFrame, other: pd.DataFrame, n: int = 800) -> dict:
    vectorizer = TfidfVectorizer(
        analyzer="char_wb", ngram_range=(3, 5), min_df=2, max_features=60_000
    )
    fit = vectorizer.fit_transform(pd.concat([official["text"], other["text"]]))
    off = fit[: len(official)]
    rest = fit[len(official):]
    if rest.shape[0] > n:
        pick = np.random.default_rng(0).choice(rest.shape[0], n, replace=False)
        rest = rest[pick]
    best = cosine_similarity(rest, off).max(1)
    return {
        "mean": round(float(best.mean()), 3),
        "p95": round(float(np.percentile(best, 95)), 3),
        "max": round(float(best.max()), 3),
    }


def main() -> int:
    official, pool, new = load()
    report = {
        "rows": {"official": len(official), "pool": len(pool), "new": len(new)},
        "style": {
            "official": style(official),
            "pool": style(pool),
            "new": style(new),
        },
        "domain_auc": {
            "official_vs_pool": domain_auc(official, pool),
            "official_vs_new": domain_auc(official, new),
            "pool_vs_new": domain_auc(pool, new),
        },
        "nearest_official": {
            "pool": nearest_official(official, pool),
            "new": nearest_official(official, new),
        },
    }
    out = ROOT / "artifacts" / "official_similarity"
    out.mkdir(parents=True, exist_ok=True)
    (out / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")
    (out / "report.md").write_text(render(report))
    print(json.dumps(report, indent=2))
    return 0


def render(report: dict) -> str:
    s = report["style"]
    d = report["domain_auc"]
    n = report["nearest_official"]
    lines = [
        "# How close are pool / self-made to the official GLM rows?",
        "",
        f"Official {report['rows']['official']} rows, pool {report['rows']['pool']:,}, "
        f"self-made {report['rows']['new']:,}.",
        "",
        "| metric | official | pool | new |",
        "| --- | ---: | ---: | ---: |",
    ]
    for key in s["official"]:
        lines.append(f"| {key} | {s['official'][key]} | {s['pool'][key]} | {s['new'][key]} |")
    lines += [
        "",
        "Domain separability (balanced 300 vs 300, 80/20 split, 5 seeds):",
        "",
        "| pair | AUC | accuracy |",
        "| --- | ---: | ---: |",
    ]
    for name, info in d.items():
        lines.append(f"| {name} | {info['auc']} | {info['accuracy']} |")
    lines += [
        "",
        "Nearest-neighbour cosine to the official rows (higher = more overlap):",
        "",
        "| data | mean | p95 | max |",
        "| --- | ---: | ---: | ---: |",
    ]
    for name, info in n.items():
        lines.append(f"| {name} | {info['mean']} | {info['p95']} | {info['max']} |")
    lines += [
        "",
        "A lower official-vs-X AUC means X sits closer to the official distribution.",
        "",
    ]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    sys.exit(main())
