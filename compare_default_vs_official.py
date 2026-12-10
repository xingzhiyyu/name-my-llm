#!/usr/bin/env python3
"""Default reasoning arm vs the official rows (same 150 reconstructed prompts).

Compares, on the 150 reconstructed prompts:
* official rows in ``train.csv`` (glm-5.3 / glm-5.3-flash, 300 rows)
* ``--default`` arm: default thinking setting (no thinking / reasoning_effort
  fields sent, script flag ``--reasoning-effort none``), max_tokens 16000
* optional ``--low`` arm: ``reasoning_effort=low`` on the same prompts

Reports style, per-model length direction, domain separability against the
official rows, nearest-neighbour cosine, and length-only CV.

Usage:
    .venv/bin/python compare_default_vs_official.py \
        --default data_sources/glm/train_recon/glm_train_default.csv \
        [--low data_sources/glm/train_recon/glm_train_low.csv] \
        --out artifacts/default_reasoning
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer

sys.path.insert(0, str(Path(__file__).resolve().parent))
from compare_batches_overview import GLM_MODELS, ROOT, cv_domain, style_row  # noqa: E402


def load_arm(path: Path, name: str) -> pd.DataFrame:
    frame = pd.read_csv(path)
    frame["prompt_id"] = frame["prompt_id"].astype(str)
    frame = frame[frame["model"].isin(GLM_MODELS)].copy()
    frame["dataset"] = name
    return frame


def style_table(frames: dict[str, pd.DataFrame]) -> pd.DataFrame:
    rows = []
    for name, frame in frames.items():
        feats = pd.DataFrame([style_row(t) for t in frame["response"]])
        rec = {"dataset": name, "n": len(feats)}
        for col in feats.columns:
            rec[f"{col}_mean"] = float(feats[col].mean())
        rec["words_median"] = float(feats["words"].median())
        rec["words_sd"] = float(feats["words"].std())
        rows.append(rec)
    return pd.DataFrame(rows).set_index("dataset")


def model_gap(frame: pd.DataFrame) -> dict:
    w = frame.assign(n=frame["response"].str.split().str.len())
    piv = w.pivot_table(index="prompt_id", columns="model", values="n").dropna()
    diff = piv["glm-5.3-flash"] - piv["glm-5.3"]
    return {
        "n_prompts": int(len(piv)),
        "glm_words": float(piv["glm-5.3"].mean()),
        "flash_words": float(piv["glm-5.3-flash"].mean()),
        "diff_mean": float(diff.mean()),
        "flash_longer_share": float((diff > 0).mean()),
    }


def length_only_cv(frame: pd.DataFrame) -> tuple[float, float]:
    y = (frame["model"] == "glm-5.3-flash").astype(int).to_numpy()
    n = frame["response"].str.split().str.len().to_numpy().reshape(-1, 1)
    groups = frame["prompt_id"].to_numpy()
    accs = []
    for tr, te in StratifiedGroupKFold(5, shuffle=True, random_state=0).split(n, y, groups):
        clf = make_pipeline(FunctionTransformer(lambda x: x), LogisticRegression())
        clf.fit(n[tr], y[tr])
        accs.append(float((clf.predict(n[te]) == y[te]).mean()))
    return float(np.mean(accs)), float(np.std(accs))


def nn_to_official(source: pd.DataFrame, official: pd.DataFrame) -> tuple[float, float, float]:
    v = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=2, sublinear_tf=True)
    S = v.fit_transform(source["response"].tolist())
    T = v.transform(official["response"].tolist())
    sims = (S @ T.T).toarray()
    sims /= np.maximum(np.outer(np.sqrt(S.multiply(S).sum(1)).A.ravel(),
                                np.sqrt(T.multiply(T).sum(1)).A.ravel()), 1e-9)
    best = sims.max(1)
    return float(best.mean()), float(np.quantile(best, 0.95)), float(best.max())


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--default", default=None,
                    help="named arm 'default' (kept for compatibility)")
    ap.add_argument("--low", default=None, help="named arm 'low'")
    ap.add_argument("--arm", action="append", default=None,
                    metavar="NAME=PATH", help="arbitrary named arm, repeatable")
    ap.add_argument("--out", default="artifacts/default_reasoning")
    args = ap.parse_args()

    official = pd.read_csv(ROOT / "train.csv").rename(columns={"text": "response"})
    official = official[official["model"].isin(GLM_MODELS)].copy()
    official["prompt_id"] = official["prompt_id"].astype(str)
    official["dataset"] = "official"

    frames = {"official": official}
    arms: list[tuple[str, str]] = []
    for spec in args.arm or []:
        name, _, path = spec.partition("=")
        arms.append((name.strip(), path.strip()))
    if not arms:
        if args.default:
            arms.append(("default", args.default))
        if args.low:
            arms.append(("low", args.low))
    for name, path in arms:
        frames[name] = load_arm(ROOT / path, name)

    out = ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)
    style = style_table(frames)
    style.to_csv(out / "style.csv")

    gaps = {name: model_gap(f) for name, f in frames.items() if name != "official"}
    gaps["official"] = model_gap(official)
    pd.DataFrame(gaps).T.to_csv(out / "model_gap.csv")

    dom = []
    for name in [k for k in frames if k != "official"]:
        other = frames[name]
        n_other = min(300, len(other))
        bacc, auc = cv_domain(official["response"].sample(300, random_state=0).tolist(),
                              other["response"].sample(n_other, random_state=0).tolist())
        a_lm = official[official["response"].str.split().str.len().between(100, 140)]["response"]
        b_lm = other[other["response"].str.split().str.len().between(100, 140)]["response"]
        bacc_lm = float("nan")
        if len(a_lm) >= 60 and len(b_lm) >= 60:
            bacc_lm, _ = cv_domain(
                a_lm.sample(min(80, len(a_lm)), random_state=1).tolist(),
                b_lm.sample(min(80, len(b_lm)), random_state=1).tolist())
        nn = nn_to_official(other, official)
        len_cv = length_only_cv(other)
        dom.append({"dataset": name, "bacc": bacc, "auc": auc,
                    "bacc_length_matched": bacc_lm,
                    "nn_mean": nn[0], "nn_p95": nn[1], "nn_max": nn[2],
                    "length_only_acc": len_cv[0], "length_only_sd": len_cv[1]})
    dom = pd.DataFrame(dom)

    off_words = official["response"].str.split().str.len().to_numpy()
    ks = {}
    for name in [k for k in frames if k != "official"]:
        ow = frames[name]["response"].str.split().str.len().to_numpy()
        res = ks_2samp(off_words, ow)
        ks[name] = {"ks": float(res.statistic), "p": float(res.pvalue),
                    "iqr": [float(np.percentile(ow, 25)), float(np.percentile(ow, 75))]}

    off_len_cv = length_only_cv(official)
    metrics = {
        "style": style.to_dict(orient="index"),
        "model_gap": gaps,
        "domain_vs_official": dom.to_dict(orient="records"),
        "word_count_ks": ks,
        "official_length_only": {"acc": off_len_cv[0], "sd": off_len_cv[1]},
    }
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))

    # report
    lines = [
        "# 默认推理档位 vs 官方（同一批 150 条重建 prompt）",
        "",
        "官方 300 行来自 `train.csv`；重建 prompt 来自 `data_sources/prompts/train_recon/ntl_train_prompts_reconstructed.csv`。",
        "default 臂：不发送 thinking / reasoning_effort（服务端默认），max_tokens 16000。",
        "",
        "## 表面文风",
        "",
        "| 指标 | official | " + " | ".join([k for k in frames if k != "official"]) + " |",
        "| --- | ---: | " + " | ".join("---:" for _ in [k for k in frames if k != "official"]) + " |",
    ]
    cols = [("平均词数", "words_mean", 1), ("词数中位数", "words_median", 1),
            ("词数标准差", "words_sd", 1), ("平均句长（词）", "sent_words_mean", 1),
            ("类符/形符比", "ttr_mean", 3), ("数字/千字符", "digits_per_k_mean", 2),
            ("破折号/千字符", "emdash_per_k_mean", 2), ("分号/千字符", "semicolon_per_k_mean", 2),
            ("冒号/千字符", "colon_per_k_mean", 2), ("括号/千字符", "paren_per_k_mean", 2),
            ("缩写数", "contractions_mean", 2), ("markdown 比例", "markdown_any_mean", 3),
            ("换行数", "newlines_mean", 3)]
    for label, col, nd in cols:
        if col not in style.columns:
            continue
        lines.append(f"| {label} | " + " | ".join(
            f"{style.loc[d, col]:.{nd}f}" for d in frames) + " |")
    lines += [
        "",
        "## 同 prompt 下两个模型的词数差（flash − glm-5.3）",
        "",
        "| 数据 | prompt 组 | glm-5.3 | glm-5.3-flash | 差值均值 | flash 更长比例 |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name, g in gaps.items():
        lines.append(f"| {name} | {g['n_prompts']} | {g['glm_words']:.1f} | "
                     f"{g['flash_words']:.1f} | {g['diff_mean']:+.1f} | "
                     f"{g['flash_longer_share']:.0%} |")
    lines += [
        "",
        "## 与官方的域可分性 / 相似度",
        "",
        "| 数据 | 平衡准确率 | AUC | 长度对齐后 | 最近邻余弦（均值） | 只用词数 5 折 |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in dom.itertuples():
        lines.append(f"| {row.dataset} | {row.bacc:.3f} | {row.auc:.3f} | "
                     f"{row.bacc_length_matched:.3f} | {row.nn_mean:.3f} | "
                     f"{row.length_only_acc:.3f} ± {row.length_only_sd:.3f} |")
    lines += [
        "",
        "## 词数分布与官方的重合度",
        "",
        "| 数据 | KS 距离 | 官方 IQR | 该数据 IQR |",
        "| --- | ---: | --- | --- |",
    ]
    for name, v in ks.items():
        lines.append(f"| {name} | {v['ks']:.3f} | 67–157 | {v['iqr'][0]:.0f}–{v['iqr'][1]:.0f} |")
    lines.append("")
    (out / "report.md").write_text("\n".join(lines))
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    sys.exit(main())
