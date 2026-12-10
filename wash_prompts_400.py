#!/usr/bin/env python3
"""Wash the new 400 prompts (520-919) and turn them into a generation set.

Two fixes, both driven by the comparison against the official rows:

1. Template: 300/400 prompts end with the same sentence
   "Answer in one self-contained paragraph of roughly 80-120 words."
   -> re-phrase the length/format clause with the 10 variants used for the
   first 520 (core instruction stays first, so the opening is unchanged).
2. Length: the targets sit in a narrow 80-120 band (sd 12.5) while the official
   rows span 36-256 words (sd 57.6).
   -> draw the per-row target N from the official 300-row empirical distribution.

Usage: .venv/bin/python wash_prompts_400.py
Writes: data_sources/prompts/washed/ntl_prompts_520_919_washed.csv
        artifacts/prompt_wash400/{report.md,washed_with_variant.csv,metrics.json}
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
from compare_batches_overview import ROOT, DS, prompt_row  # noqa: E402
from wash_prompts_520 import VARIANTS, pick  # noqa: E402

OUT = ROOT / "artifacts" / "prompt_wash400"
OUTPUT = DS / "prompts/washed/ntl_prompts_520_919_washed.csv"
SEED = 2027

SUFFIX_PATTERNS = [
    re.compile(r"\s*Answer in one self-contained paragraph of roughly [\d\s\-\u2013]+ words\.\s*$", re.I),
    re.compile(r"\s*Write in about \d+ words, as a single paragraph, with no headings or lists\.\s*$", re.I),
    re.compile(r"\s*Write in about \d+ words\.\s*$", re.I),
]


def split_prompt(text: str) -> tuple[str, int | None]:
    """Return (core instruction, explicit target length if any)."""
    core = re.sub(r"\s+", " ", str(text)).strip()
    n = None
    m = re.search(r"about (\d+) words", core)
    if m:
        n = int(m.group(1))
    for pattern in SUFFIX_PATTERNS:
        if pattern.search(core):
            core = pattern.sub("", core).strip()
            break
    if core and not core.endswith(("?", ".", "!")):
        core += "."
    return core, n


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    frame = pd.read_csv(DS / "prompts/batches/ntl_prompts_520_919.csv")
    frame["prompt_id"] = frame["prompt_id"].astype(str)

    official = pd.read_csv(ROOT / "train.csv")
    official = official[official["model"].isin(("glm-5.3", "glm-5.3-flash"))]
    off_words = official["text"].str.split().str.len().to_numpy()

    rng = np.random.default_rng(SEED)
    rows = []
    for _, row in frame.iterrows():
        core, explicit = split_prompt(row["prompt"])
        n = int(np.clip(round(float(rng.choice(off_words))), 40, 260))
        variant = pick(row["prompt_id"] + "_400")
        rows.append({"prompt_id": row["prompt_id"], "target_length": n,
                     "old_target": int(row["target_length"]), "variant": variant,
                     "prompt": VARIANTS[variant](core, n)})
    washed = pd.DataFrame(rows)

    assert len(washed) == 400
    assert washed["prompt_id"].is_unique
    assert washed["prompt"].str.contains("headings or lists").all()
    assert washed["prompt"].str.contains(r"(?:about|around|roughly) \d+ words", case=False).all()

    washed[["prompt_id", "target_length", "prompt"]].to_csv(OUTPUT, index=False)
    washed.to_csv(OUT / "washed_with_variant.csv", index=False)

    before = pd.DataFrame([prompt_row(p) for p in frame["prompt"]])
    after = pd.DataFrame([prompt_row(p) for p in washed["prompt"]])
    ks = ks_2samp(washed["target_length"], off_words)

    metrics = {
        "n": len(washed),
        "variant_mix": washed["variant"].value_counts().to_dict(),
        "target_before": {"mean": float(frame["target_length"].mean()),
                          "sd": float(frame["target_length"].std()),
                          "median": float(frame["target_length"].median())},
        "target_after": {"mean": float(washed["target_length"].mean()),
                         "sd": float(washed["target_length"].std()),
                         "median": float(washed["target_length"].median())},
        "target_vs_official_ks": float(ks.statistic),
        "prompt_words_before": float(before["words_raw"].mean()),
        "prompt_words_after": float(after["words_raw"].mean()),
        "starts_verb_before": float(before["starts_verb"].mean()),
        "starts_verb_after": float(after["starts_verb"].mean()),
    }
    (OUT / "metrics.json").write_text(json.dumps(metrics, indent=2))

    lines = [
        "# 新 400 条的句式清洗 + 长度重设",
        "",
        f"输出：`{OUTPUT.relative_to(ROOT)}`（400 条，`prompt_id` 不变，`target_length` 重设）。",
        "",
        "## 改了什么",
        "",
        "1. 末句模板：300/400 条原本共用 “Answer in one self-contained paragraph of roughly 80-120 words.”，",
        "   换成前 520 用的 10 种写法，核心指令仍在最前（开头不变）。",
        "2. 目标长度：原来集中在 80–120（sd %.1f），改成从官方 300 行词数经验分布抽样。" % metrics["target_before"]["sd"],
        "",
        "## 结果",
        "",
        "| 指标 | 清洗前 | 清洗后 | 官方（参考） |",
        "| --- | ---: | ---: | ---: |",
        f"| target 均值 | {metrics['target_before']['mean']:.0f} | {metrics['target_after']['mean']:.0f} | 114.8 |",
        f"| target 标准差 | {metrics['target_before']['sd']:.1f} | {metrics['target_after']['sd']:.1f} | 57.6 |",
        f"| target 中位 | {metrics['target_before']['median']:.0f} | {metrics['target_after']['median']:.0f} | 104.5 |",
        f"| prompt 平均词数 | {metrics['prompt_words_before']:.1f} | {metrics['prompt_words_after']:.1f} | 30.7（recon） |",
        f"| 动词开头 | {metrics['starts_verb_before']:.1%} | {metrics['starts_verb_after']:.1%} | 94.0%（recon） |",
        f"| target 分布 vs 官方 KS | — | {metrics['target_vs_official_ks']:.3f} | — |",
        "",
        "## 10 种写法用量",
        "",
        "| 写法 | 条数 |",
        "| --- | ---: |",
    ]
    for name, count in washed["variant"].value_counts().items():
        lines.append(f"| {name} | {count} |")
    lines += ["", "## 样例", ""]
    for variant in list(VARIANTS)[:5]:
        sample = washed[washed["variant"] == variant]
        if len(sample):
            lines.append(f"- **{variant}**：{sample['prompt'].iloc[0]}")
    lines.append("")
    (OUT / "report.md").write_text("\n".join(lines))

    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    sys.exit(main())
