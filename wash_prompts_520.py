#!/usr/bin/env python3
"""De-template the first 520 prompts (p001-p120 + 120-519).

Every prompt currently ends with the same sentence:

    "Write in about {N} words, as a single paragraph, with no headings or lists."

so the corpus has one recognizable mould: short imperative core + identical
14-word suffix, 89% of prompts starting with a verb.  This script keeps the
instruction and the length/format constraint but rewrites the sentence pattern
into 8 variants (constraint fronted, instruction first, colon form, parenthetical,
task framing, ...), chosen deterministically per prompt so the mix is balanced
and the output is reproducible.

Usage: .venv/bin/python wash_prompts_520.py
Writes: data_sources/prompts/washed/ntl_prompts_520_washed.csv
        artifacts/prompt_wash/{report.md,samples.md}
"""

from __future__ import annotations

import hashlib
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from compare_batches_overview import ROOT, DS, prompt_row  # noqa: E402

OUT = ROOT / "artifacts" / "prompt_wash"
OUTPUT = DS / "prompts/washed/ntl_prompts_520_washed.csv"

CANON = re.compile(
    r"^(?P<core>.*?)\s*Write in about (?P<n>\d+) words, as a single paragraph, "
    r"with no headings or lists\.?\s*$",
    re.I | re.S,
)
LOOSE = re.compile(r"^(?P<core>.*?)\s*Write in about (?P<n>\d+) words\.?\s*$", re.I | re.S)


def parse(prompt: str) -> tuple[str, int]:
    text = re.sub(r"\s+", " ", str(prompt)).strip()
    m = CANON.match(text) or LOOSE.match(text)
    if m:
        core, n = m.group("core").strip(), int(m.group("n"))
    else:  # last resort: keep the text, pull the first "<n> words" number
        nums = re.findall(r"about (\d+) words", text)
        if not nums:
            raise ValueError(f"cannot parse prompt: {text[:120]}")
        core, n = text, int(nums[0])
    if core and not core.endswith(("?", ".", "!")):
        core += "."
    return core, n


# All variants keep the core instruction first, so the prompt still opens with the
# original (mostly verb-initial) sentence -- recon/official prompts are 94%
# verb-initial and the pool 79%, so fronting the constraint would move away from
# them. Only the length/format sentence is re-phrased.
VARIANTS = {
    "answer": lambda c, n: f"{c} Answer in about {n} words, as a single paragraph, with no headings or lists.",
    "keep": lambda c, n: f"{c} Keep it to roughly {n} words in one paragraph, without headings or lists.",
    "colon": lambda c, n: f"{c} Format: a single paragraph of about {n} words, no headings or lists.",
    "paren": lambda c, n: f"{c} (About {n} words, one paragraph, no headings or lists.)",
    "budget": lambda c, n: f"{c} You have about {n} words: one paragraph only, no headings or lists.",
    "dash": lambda c, n: f"{c.rstrip(chr(46))} \u2014 around {n} words, single paragraph, no headings or lists, please.",
    "twosentence": lambda c, n: f"{c} The reply should run to about {n} words as a single paragraph; no headings or lists, please.",
    "aim": lambda c, n: f"{c} Aim for about {n} words, one paragraph, no headings or lists.",
    "length": lambda c, n: f"{c} Length: roughly {n} words; one paragraph; no headings or lists.",
    "plain": lambda c, n: f"{c} Write about {n} words in a single paragraph, without headings or lists.",
}
ORDER = list(VARIANTS)


def pick(prompt_id: str) -> str:
    h = int(hashlib.sha1(prompt_id.encode()).hexdigest(), 16)
    return ORDER[h % len(ORDER)]


def load_originals() -> pd.DataFrame:
    bank = pd.read_csv(DS / "prompts/batches/ntl_prompt_bank_100.csv")[["prompt_id", "prompt"]]
    bank["target_length"] = pd.read_csv(DS / "prompts/batches/ntl_prompt_bank_100.csv")["target_words"]
    parts = [bank]
    for name in ("120_219", "220_319", "320_519"):
        frame = pd.read_csv(DS / f"ntl_prompts_{name}.csv")[["prompt_id", "target_length", "prompt"]]
        parts.append(frame)
    frame = pd.concat(parts, ignore_index=True)
    frame["prompt_id"] = frame["prompt_id"].astype(str)
    return frame


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    frame = load_originals()
    assert len(frame) == 520, len(frame)
    assert frame["prompt_id"].is_unique

    rows = []
    for _, row in frame.iterrows():
        core, n_from_text = parse(row["prompt"])
        n = int(row["target_length"]) if pd.notna(row["target_length"]) else n_from_text
        if n != n_from_text:
            core = f"{core} (about {n} words)"
        variant = pick(row["prompt_id"])
        rows.append({"prompt_id": row["prompt_id"], "target_length": n,
                     "variant": variant, "prompt": VARIANTS[variant](core, n)})
    washed = pd.DataFrame(rows)

    # checks
    assert len(washed) == 520
    assert washed["prompt"].str.contains(r"headings or lists", case=False).all()
    assert washed["prompt"].str.contains(r"\b\d+ words\b").all()
    assert washed["prompt"].is_unique

    washed[["prompt_id", "target_length", "prompt"]].to_csv(OUTPUT, index=False)
    washed.to_csv(OUT / "washed_with_variant.csv", index=False)

    before = pd.DataFrame([prompt_row(p) for p in frame["prompt"]])
    after = pd.DataFrame([prompt_row(p) for p in washed["prompt"]])

    def summary(f: pd.DataFrame) -> dict:
        return {
            "words_mean": float(f["words_raw"].mean()),
            "words_sd": float(f["words_raw"].std()),
            "starts_verb": float(f["starts_verb"].mean()),
            "ends_question": float(f["ends_question"].mean()),
            "clauses": float(f["clauses"].mean()),
            "ttr": float(f["ttr_core"].mean()),
            "distinct_openers": int(f["words_raw"].size and
                                    pd.Series([p.split()[:2].__str__() for p in washed["prompt"]]).nunique()),
        }

    canon = re.compile(r"Write in about \d+ words, as a single paragraph, with no headings or lists", re.I)

    def constraint_phrase(text: str) -> str:
        text = re.sub(r"\b\d+\b", "N", str(text))
        parts = re.split(r"(?<=[.?;:])\s+", text)
        hit = [p for p in parts if "words" in p or "word" in p]
        return re.sub(r"\s+", " ", hit[-1]).strip() if hit else ""

    def stats(frame_: pd.DataFrame, prompts) -> dict:
        ph = pd.Series([constraint_phrase(p) for p in prompts])
        return {
            "words_mean": float(frame_["words_raw"].mean()),
            "words_sd": float(frame_["words_raw"].std()),
            "starts_verb": float(frame_["starts_verb"].mean()),
            "clauses": float(frame_["clauses"].mean()),
            "canonical_suffix_share": float(pd.Series(prompts).str.contains(canon).mean()),
            "constraint_variants": int(ph.nunique()),
            "modal_constraint_share": float(ph.value_counts(normalize=True).iloc[0]) if len(ph) else 0.0,
        }

    stat_before = stats(before, frame["prompt"])
    stat_after = stats(after, washed["prompt"])

    opener_before = frame["prompt"].str.split().str[:2].str.join(" ")
    opener_after = washed["prompt"].str.split().str[:2].str.join(" ")

    mix = washed["variant"].value_counts().to_dict()

    lines = [
        "# 前 520 条 prompt 的句式清洗",
        "",
        f"输出：`{OUTPUT.relative_to(ROOT)}`（520 条，`prompt_id` / `target_length` 不变）。",
        "",
        "原模板：`<核心指令> Write in about N words, as a single paragraph, with no headings or lists.`",
        "清洗后：保留指令语义、字数与格式约束，只把这一句换成 10 种写法，核心指令仍在最前",
        "（官方重建 prompt 94% 以动词开头、pool 79%，所以不把约束前置，否则会偏离更远）。",
        "",
        "## 句式分布变化",
        "",
        "| 指标 | 清洗前 | 清洗后 |",
        "| --- | ---: | ---: |",
        f"| 平均词数 | {stat_before['words_mean']:.1f} | {stat_after['words_mean']:.1f} |",
        f"| 词数标准差 | {stat_before['words_sd']:.1f} | {stat_after['words_sd']:.1f} |",
        f"| 以动词开头 | {stat_before['starts_verb']:.1%} | {stat_after['starts_verb']:.1%} |",
        f"| 分句数 | {stat_before['clauses']:.2f} | {stat_after['clauses']:.2f} |",
        f"| 逐字沿用原后缀 | {stat_before['canonical_suffix_share']:.1%} | {stat_after['canonical_suffix_share']:.1%} |",
        f"| 句式模板数 | 1 | {washed['variant'].nunique()} |",
        f"| 最常见那种写法占比 | {stat_before['canonical_suffix_share']:.1%} | {washed['variant'].value_counts(normalize=True).iloc[0]:.1%} |",
        "",
        "## 10 种写法用量",
        "",
        "| 句式 | 条数 |",
        "| --- | ---: |",
    ]
    for name, count in sorted(mix.items(), key=lambda kv: -kv[1]):
        lines.append(f"| {name} | {count} |")
    lines += ["", "## 样例", ""]
    for variant in ORDER:
        sample = washed[washed["variant"] == variant]["prompt"].iloc[0]
        lines.append(f"- **{variant}**：{sample}")
    lines.append("")
    (OUT / "report.md").write_text("\n".join(lines))

    metrics = {"before": stat_before, "after": stat_after,
               "variant_mix": mix, "n": len(washed)}
    (OUT / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    sys.exit(main())
