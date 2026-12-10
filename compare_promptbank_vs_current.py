#!/usr/bin/env python3
"""Prompt-bank vs current prompts: distribution differences.

Prompt sets
-----------
* ``bank``   - ``data_sources/prompts/batches/ntl_prompt_bank_100.csv`` (120 self-made prompts,
               p001-p120, each with domain / task_type / target_words / style)
* ``recon``  - ``data_sources/prompts/train_recon/ntl_train_prompts_reconstructed.csv`` (150 prompts
               reconstructed from the official passages; no explicit length spec)
* ``new400`` - ``data_sources/prompts/batches/ntl_prompts_520_919.csv`` (the 400 new questions)

Compares: length specification, surface shape of the core prompt text, domain /
task-type mix, lexical distinctiveness, and how separable the sets are.

Usage: .venv/bin/python compare_promptbank_vs_current.py
Writes: artifacts/promptbank_vs_current/{report.md,metrics.json}
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

sys.path.insert(0, str(Path(__file__).resolve().parent))
from compare_batches_overview import ROOT, DS, cv_domain, prompt_row, strip_spec  # noqa: E402

OUT = ROOT / "artifacts" / "promptbank_vs_current"

BANK_SUFFIX = re.compile(
    r"\s*Write in about\s*\d+[\d\s\-\u2013]*words[^.]*\.\s*$", re.I)
NEW_SUFFIX = re.compile(
    r"\s*Write in about\s*\d+[\d\s\-\u2013]*words[^.]*\.\s*$", re.I)


def core(text: str) -> str:
    text = BANK_SUFFIX.sub("", str(text))
    text = re.sub(r"\s*Write a single paragraph of about \d+ words[^.]*\.\s*$", "", text, flags=re.I)
    return re.sub(r"\s+", " ", text).strip()


DOMAIN_MAP = {
    "creative_prose": "creative", "creative prose": "creative", "creative_style": "creative",
    "computer_science": "computer science", "computer science": "computer science",
    "opinion_gray": "opinion/advice", "daily_advice": "opinion/advice",
    "structured_explain": "structured", "reasoning_tech": "reasoning/tech",
}

TASK_MAP = {
    "explain": "explain", "explain concept": "explain",
    "describe": "describe/narrate", "describe/narrate": "describe/narrate",
    "narrate": "describe/narrate", "story": "story", "story/fiction": "story",
    "argue": "argue/opinion", "argue/opinion": "argue/opinion",
    "compare": "compare", "creative prose": "creative",
}


def norm_label(value: str, mapping: dict) -> str:
    text = str(value).strip().lower().replace("_", " ")
    return mapping.get(str(value).strip().lower(), mapping.get(text, text))


def load_sets():
    bank = pd.read_csv(DS / "prompts/batches/ntl_prompt_bank_100.csv")
    bank["core"] = bank["prompt"].map(core)
    bank["length_spec"] = bank["target_words"].astype(int)
    bank["domain_n"] = bank["domain"].map(lambda v: norm_label(v, DOMAIN_MAP))
    bank["task_n"] = bank["task_type"].map(lambda v: norm_label(v, TASK_MAP))

    recon = pd.read_csv(DS / "prompts/train_recon/ntl_train_prompts_reconstructed.csv")
    recon["core"] = recon["inferred_prompt"].map(core)
    recon["length_spec"] = np.nan  # no explicit target length in the source
    recon["domain_n"] = recon["domain"].map(lambda v: norm_label(v, DOMAIN_MAP))
    recon["task_n"] = recon["task_type"].map(lambda v: norm_label(v, TASK_MAP))

    new = pd.read_csv(DS / "prompts/batches/ntl_prompts_520_919.csv")
    new["core"] = new["prompt"].map(core)
    new["length_spec"] = new["target_length"].astype(int)
    return {"bank": bank, "recon": recon, "new400": new}


def surface(frame: pd.DataFrame) -> dict:
    feats = pd.DataFrame([prompt_row(t) for t in frame["core"]])
    return {
        "n": len(frame),
        "words_core": float(feats["words_core"].mean()),
        "words_sd": float(feats["words_core"].std()),
        "words_median": float(feats["words_core"].median()),
        "ends_question": float(feats["ends_question"].mean()),
        "starts_verb": float(feats["starts_verb"].mean()),
        "clauses": float(feats["clauses"].mean()),
        "numbers": float(feats["numbers"].mean()),
        "second_person": float(feats["second_person"].mean()),
        "ttr": float(feats["ttr_core"].mean()),
        "length_spec_mean": float(frame["length_spec"].mean()) if frame["length_spec"].notna().any() else None,
        "has_length_spec": float(frame["length_spec"].notna().mean()),
    }


def top_words(a, b, k=12):
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression

    v = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=30_000, sublinear_tf=True)
    X = v.fit_transform(list(a) + list(b))
    y = np.array([1] * len(a) + [0] * len(b))
    clf = LogisticRegression(C=1.0, max_iter=2000, class_weight="balanced").fit(X, y)
    names = np.array(v.get_feature_names_out())
    coef = clf.coef_[0]
    o = np.argsort(coef)
    return names[o[::-1][:k]].tolist(), names[o[:k]].tolist()


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    sets = load_sets()
    table = {name: surface(f) for name, f in sets.items()}

    domain_mix = {}
    for name in ("bank", "recon"):
        vc = sets[name]["domain_n"].value_counts(normalize=True).round(3)
        domain_mix[name] = vc.to_dict()

    task_mix = {}
    for name in ("bank", "recon"):
        vc = sets[name]["task_n"].value_counts(normalize=True).round(3)
        task_mix[name] = vc.to_dict()

    # length specification comparison
    length = {}
    for name in ("bank", "new400"):
        s = sets[name]["length_spec"].dropna()
        length[name] = {"mean": float(s.mean()), "median": float(s.median()),
                        "min": float(s.min()), "max": float(s.max()), "n": int(len(s))}

    # separability
    pairs = []
    for a, b in (("bank", "recon"), ("bank", "new400"), ("recon", "new400")):
        aa = sets[a]["core"].to_numpy()
        bb = sets[b]["core"].to_numpy()
        rng = np.random.default_rng(0)
        aa_s = rng.choice(aa, min(150, len(aa)), replace=False)
        bb_s = rng.choice(bb, min(150, len(bb)), replace=False)
        bacc, auc = cv_domain(aa_s.tolist(), bb_s.tolist())
        pairs.append({"a": a, "b": b, "bacc": bacc, "auc": auc})
    sep = pd.DataFrame(pairs)

    bank_only, recon_only = top_words(sets["bank"]["core"].tolist(),
                                      sets["recon"]["core"].tolist())

    # vocabulary overlap
    def types(series):
        toks = set()
        for t in series:
            toks.update(re.findall(r"[a-z']+", str(t).lower()))
        return toks

    tb, tr = types(sets["bank"]["core"]), types(sets["recon"]["core"])
    jaccard = len(tb & tr) / len(tb | tr)

    metrics = {
        "surface": table,
        "length_spec": length,
        "domain_mix": domain_mix,
        "task_mix": task_mix,
        "separability": sep.to_dict(orient="records"),
        "jaccard_bank_recon": jaccard,
        "top_words": {"bank": bank_only, "recon": recon_only},
    }
    (OUT / "metrics.json").write_text(json.dumps(metrics, indent=2))

    lines = [
        "# Prompt bank vs 现在的提示词：分布区别",
        "",
        "* bank = `prompts/batches/ntl_prompt_bank_100.csv`（120 条，p001–p120）",
        "* recon = 官方 150 条重建 prompt（无显式字数要求）",
        "* new400 = `prompts/batches/ntl_prompts_520_919.csv`（400 条）",
        "",
        "## 题面形状（去掉末尾字数/格式后缀后）",
        "",
        "| 指标 | bank | recon | new400 |",
        "| --- | ---: | ---: | ---: |",
    ]
    rows = [
        ("条数", "n", 0), ("平均词数", "words_core", 1), ("词数中位", "words_median", 1),
        ("词数标准差", "words_sd", 1), ("以问号结尾", "ends_question", 3),
        ("以动词开头", "starts_verb", 3), ("分句数", "clauses", 2),
        ("含数字", "numbers", 2), ("第二人称率", "second_person", 3),
        ("类符/形符比", "ttr", 3), ("有显式字数要求", "has_length_spec", 2),
    ]
    for label, key, nd in rows:
        lines.append("| " + label + " | " + " | ".join(
            f"{table[n][key]:.{nd}f}" if isinstance(table[n][key], float) else str(table[n][key])
            for n in ("bank", "recon", "new400")) + " |")
    lines += [
        "",
        "## 字数要求",
        "",
        "| 数据集 | 有显式字数的比例 | 均值 | 中位 | 范围 |",
        "| --- | ---: | ---: | ---: | --- |",
        f"| bank | {table['bank']['has_length_spec']:.0%} | {length['bank']['mean']:.0f} | "
        f"{length['bank']['median']:.0f} | {length['bank']['min']:.0f}–{length['bank']['max']:.0f} |",
        f"| recon | 0% | — | — | 只有观测词数中位 59–157 |",
        f"| new400 | {table['new400']['has_length_spec']:.0%} | {length['new400']['mean']:.0f} | "
        f"{length['new400']['median']:.0f} | {length['new400']['min']:.0f}–{length['new400']['max']:.0f} |",
        "",
        "## 领域构成（占比）",
        "",
        "| 领域 | bank | recon |",
        "| --- | ---: | ---: |",
    ]
    doms = sorted(set(domain_mix["bank"]) | set(domain_mix["recon"]))
    for d in doms:
        lines.append(f"| {d} | {domain_mix['bank'].get(d, 0):.0%} | {domain_mix['recon'].get(d, 0):.0%} |")
    lines += [
        "",
        "## 任务类型（占比）",
        "",
        "| 任务 | bank | recon |",
        "| --- | ---: | ---: |",
    ]
    tasks = sorted(set(task_mix["bank"]) | set(task_mix["recon"]))
    for t in tasks:
        lines.append(f"| {t} | {task_mix['bank'].get(t, 0):.0%} | {task_mix['recon'].get(t, 0):.0%} |")
    lines += [
        "",
        "## 可分性与词汇",
        "",
        "| A vs B | 平衡准确率 | AUC |",
        "| --- | ---: | ---: |",
    ]
    for r in sep.itertuples():
        lines.append(f"| {r.a} vs {r.b} | {r.bacc:.3f} | {r.auc:.3f} |")
    lines += [
        "",
        f"- 词表 Jaccard（bank vs recon）：{jaccard:.3f}",
        f"- 更偏 bank 的词：{', '.join(bank_only)}",
        f"- 更偏 recon 的词：{', '.join(recon_only)}",
        "",
    ]
    (OUT / "report.md").write_text("\n".join(lines))
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    sys.exit(main())
