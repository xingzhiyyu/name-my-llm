#!/usr/bin/env python3
"""What characterises the official GLM rows, and how far is our data from them?

Official = the 300 glm-5.3 / glm-5.3-flash rows in ``train.csv`` (150 prompts x
2 models).  Compared against the new 400-question batch, the first 520, and the
pool's GLM rows.

Measures
--------
1. Response surface style per dataset.
2. Per-model profile inside the official data (what separates glm-5.3 from
   glm-5.3-flash there), plus the same split in each self-made batch.
3. Length direction: is flash longer than glm-5.3 within the same prompt?
4. Domain separability official vs each dataset (balanced, 5-fold CV, repeated).
5. Nearest-neighbour cosine from each dataset to the official rows.
6. Length-only and word-only baselines on prompt-grouped CV.

Usage:  .venv/bin/python official_fingerprint.py
Writes: artifacts/official_profile/{report.md,metrics.json,style.csv,model_gap.csv}
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import hstack
from scipy.stats import ks_2samp
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer

sys.path.insert(0, str(Path(__file__).resolve().parent))
from compare_batches_overview import (  # noqa: E402
    GLM_MODELS, ROOT, DS, cv_domain, style_row,
)

OUT = ROOT / "artifacts" / "official_profile"
OFFICIAL_PROMPT_COL = "prompt_id"


def load_groups():
    official = pd.read_csv(ROOT / "train.csv").rename(columns={"text": "response"})
    official = official[official["model"].isin(GLM_MODELS)].copy()
    official["prompt_id"] = official["prompt_id"].astype(str)
    official["dataset"] = "official"

    new = pd.read_csv(DS / "glm/batches/glm_prompts_520_919.csv")
    new["prompt_id"] = new["prompt_id"].astype(str)
    new["dataset"] = "new400"

    old = pd.concat(
        [pd.read_csv(DS / f) for f in
         ("glm/batches/glm_prompt_bank.csv", "glm/batches/glm_prompts_120_219.csv",
          "glm/batches/glm_prompts_220_319.csv", "glm/batches/glm_prompts_320_519.csv")],
        ignore_index=True,
    )
    old["prompt_id"] = old["prompt_id"].astype(str)
    old["dataset"] = "old520"

    pool = pd.read_parquet(DS / "open_pool/v18/ntl_open_pool.parquet",
                           columns=["text", "model", "prompt_canon"])
    pool = pool[pool["model"].isin(GLM_MODELS)].drop_duplicates(subset=["text"])
    pool = pool.rename(columns={"text": "response", "prompt_canon": "prompt_id"})
    pool = pool.groupby(["prompt_id", "model"], group_keys=False).head(4)
    pool["dataset"] = "pool_glm"
    return official, new, old, pool


def style_table(frames):
    rows = []
    for name, frame in frames.items():
        feats = pd.DataFrame([style_row(t) for t in frame["response"]])
        rec = {"dataset": name, "n": len(feats)}
        rec.update({f"{c}_mean": float(feats[c].mean()) for c in feats.columns})
        rec["words_median"] = float(feats["words"].median())
        rec["words_sd"] = float(feats["words"].std())
        rows.append(rec)
    return pd.DataFrame(rows).set_index("dataset")


def model_gap(frame: pd.DataFrame) -> dict:
    w = frame.assign(n=frame["response"].str.split().str.len())
    piv = w.pivot_table(index="prompt_id", columns="model", values="n")
    piv = piv.dropna()
    diff = piv["glm-5.3-flash"] - piv["glm-5.3"]
    return {
        "n_prompts": int(len(piv)),
        "glm_words": float(piv["glm-5.3"].mean()),
        "flash_words": float(piv["glm-5.3-flash"].mean()),
        "diff_mean": float(diff.mean()),
        "diff_median": float(diff.median()),
        "flash_longer_share": float((diff > 0).mean()),
    }


def per_model_feature_table(frame: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for model, sub in frame.groupby("model"):
        feats = pd.DataFrame([style_row(t) for t in sub["response"]])
        feats["model"] = model
        rows.append(feats)
    feats = pd.concat(rows, ignore_index=True)
    cols = ["words", "sent_words", "ttr", "digits_per_k", "emdash_per_k",
            "semicolon_per_k", "comma_per_k", "contractions", "you_rate",
            "i_rate", "question_per_k"]
    return feats.groupby("model")[cols].mean().T


def length_only_cv(frame: pd.DataFrame) -> float:
    """Prompt-grouped CV accuracy using word count as the only feature."""
    y = (frame["model"] == "glm-5.3-flash").astype(int).to_numpy()
    n = frame["response"].str.split().str.len().to_numpy().reshape(-1, 1)
    groups = frame["prompt_id"].to_numpy()
    accs = []
    for tr, te in StratifiedGroupKFold(5, shuffle=True, random_state=0).split(n, y, groups):
        clf = make_pipeline(FunctionTransformer(lambda x: x), LogisticRegression())
        clf.fit(n[tr], y[tr])
        accs.append(float((clf.predict(n[te]) == y[te]).mean()))
    return float(np.mean(accs)), float(np.std(accs))


def nn_cosine(source: pd.DataFrame, target: pd.DataFrame, n_source=500, n_target=300):
    rng = np.random.default_rng(0)
    src = source["response"].sample(min(n_source, len(source)), random_state=1).tolist()
    tgt = target["response"].sample(min(n_target, len(target)), random_state=2).tolist()
    v = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=2, sublinear_tf=True)
    S = v.fit_transform(src)
    T = v.transform(tgt)
    sims = (S @ T.T).toarray()
    sims /= np.maximum(np.outer(np.sqrt(S.multiply(S).sum(1)).A.ravel(),
                                np.sqrt(T.multiply(T).sum(1)).A.ravel()), 1e-9)
    best = sims.max(1)
    return float(best.mean()), float(np.quantile(best, 0.95)), float(best.max())


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    official, new, old, pool = load_groups()
    frames = {"official": official, "new400": new, "old520": old, "pool_glm": pool}

    style = style_table(frames)
    style.to_csv(OUT / "style.csv")

    gaps = {name: model_gap(frame) for name, frame in frames.items()}
    pd.DataFrame(gaps).T.to_csv(OUT / "model_gap.csv")

    off_feats = pd.DataFrame([style_row(t) for t in official["response"]])
    off_feats["model"] = official["model"].to_numpy()
    new_feats = pd.DataFrame([style_row(t) for t in new["response"]])
    new_feats["model"] = new["model"].to_numpy()

    # official vs others ------------------------------------------------------
    dom = []
    for name in ("new400", "old520", "pool_glm"):
        other = frames[name]
        a = official["response"].sample(300, random_state=0).tolist()
        b = other["response"].sample(300, random_state=0).tolist()
        bacc, auc = cv_domain(a, b)
        a_lm = official[official["response"].str.split().str.len().between(100, 140)]["response"]
        b_lm = other[other["response"].str.split().str.len().between(100, 140)]["response"]
        bacc_lm = auc_lm = float("nan")
        if len(a_lm) >= 60 and len(b_lm) >= 60:
            bacc_lm, auc_lm = cv_domain(
                a_lm.sample(min(80, len(a_lm)), random_state=1).tolist(),
                b_lm.sample(min(80, len(b_lm)), random_state=1).tolist(),
            )
        dom.append({"official_vs": name, "bacc": bacc, "auc": auc,
                    "bacc_length_matched": bacc_lm, "auc_length_matched": auc_lm})
    dom = pd.DataFrame(dom)

    nn = {name: nn_cosine(frames[name], official) for name in ("new400", "old520", "pool_glm")}

    off_words = official["response"].str.split().str.len().to_numpy()
    ks = {}
    for name in ("new400", "old520", "pool_glm"):
        other = frames[name]["response"].str.split().str.len().to_numpy()
        res = ks_2samp(off_words, other)
        ks[name] = {"ks": float(res.statistic), "p": float(res.pvalue),
                    "iqr_official": [float(np.percentile(off_words, 25)),
                                     float(np.percentile(off_words, 75))],
                    "iqr_other": [float(np.percentile(other, 25)),
                                  float(np.percentile(other, 75))]}

    len_cv = {name: length_only_cv(frames[name]) for name in frames}

    # distinctive words official vs new400 / pool -----------------------------
    def top_words(a, b, k=12):
        w = TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_features=30_000, sublinear_tf=True)
        X = w.fit_transform(list(a) + list(b))
        y = np.array([1] * len(a) + [0] * len(b))
        clf = LogisticRegression(C=1.0, max_iter=2000, class_weight="balanced").fit(X, y)
        names = np.array(w.get_feature_names_out())
        coef = clf.coef_[0]
        o = np.argsort(coef)
        return names[o[::-1][:k]].tolist(), names[o[:k]].tolist()

    off_words, new_words = top_words(official["response"].tolist(),
                                     new["response"].tolist())
    off_words_pool, pool_words = top_words(official["response"].tolist(),
                                           pool["response"].sample(800, random_state=0).tolist())

    metrics = {
        "counts": {k: int(len(v)) for k, v in frames.items()},
        "model_gap": gaps,
        "domain": dom.to_dict(orient="records"),
        "word_count_ks": ks,
        "nearest_neighbour_to_official": nn,
        "length_only_cv": {k: {"acc": v[0], "sd": v[1]} for k, v in len_cv.items()},
        "official_top_words": off_words,
        "new400_top_words": new_words,
        "official_top_words_vs_pool": off_words_pool,
        "pool_top_words": pool_words,
    }
    (OUT / "metrics.json").write_text(json.dumps(metrics, indent=2))

    # report ------------------------------------------------------------------
    off = style.loc["official"]
    lines = [
        "# 官方 GLM 行的特征",
        "",
        "官方 = `train.csv` 里 glm-5.3 / glm-5.3-flash 共 300 行（150 prompt × 2 模型）。",
        "对照：new400（520–919，800 行）、old520（1,040 行）、pool 的 GLM 行。",
        "",
        "## 表面文风",
        "",
        "| 指标 | official | new400 | old520 | pool_glm |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for label, col, nd in [
        ("平均词数", "words_mean", 1), ("词数中位数", "words_median", 1),
        ("词数标准差", "words_sd", 1),
        ("平均句长（词）", "sent_words_mean", 1), ("类符/形符比", "ttr_mean", 3),
        ("数字/千字符", "digits_per_k_mean", 2), ("破折号/千字符", "emdash_per_k_mean", 2),
        ("分号/千字符", "semicolon_per_k_mean", 2), ("冒号/千字符", "colon_per_k_mean", 2),
        ("逗号/千字符", "comma_per_k_mean", 1), ("括号/千字符", "paren_per_k_mean", 2),
        ("问号/千字符", "question_per_k_mean", 2), ("缩写数", "contractions_mean", 2),
        ("you/your 率", "you_rate_mean", 3), ("I/we 率", "i_rate_mean", 3),
        ("markdown 比例", "markdown_any_mean", 3), ("换行数", "newlines_mean", 3),
        ("项目符号数", "bullets_mean", 3),
    ]:
        if col not in style.columns:
            continue
        lines.append(f"| {label} | " + " | ".join(
            f"{style.loc[d, col]:.{nd}f}" for d in ("official", "new400", "old520", "pool_glm")) + " |")
    lines += [
        "",
        "## 同一 prompt 下两个模型的词数差（flash − glm-5.3）",
        "",
        "| 数据 | prompt 组 | glm-5.3 | glm-5.3-flash | 差值均值 | 中位数 | flash 更长的比例 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name in ("official", "new400", "old520", "pool_glm"):
        g = gaps[name]
        lines.append(
            f"| {name} | {g['n_prompts']} | {g['glm_words']:.1f} | {g['flash_words']:.1f} | "
            f"{g['diff_mean']:+.1f} | {g['diff_median']:+.1f} | {g['flash_longer_share']:.0%} |"
        )
    lines += [
        "",
        "## 只用词数的区分力",
        "",
        "| 数据 | 只用词数（prompt 分组 5 折） |",
        "| --- | ---: |",
    ]
    for name, (acc, sd) in len_cv.items():
        lines.append(f"| {name} | {acc:.3f} ± {sd:.3f} |")
    lines += [
        "",
        "## 词数分布与官方的重合度",
        "",
        "| 数据 | KS 距离 | p | 官方 IQR | 该数据 IQR |",
        "| --- | ---: | ---: | --- | --- |",
    ]
    for name, v in ks.items():
        lines.append(
            f"| {name} | {v['ks']:.3f} | {v['p']:.1e} | "
            f"{v['iqr_official'][0]:.0f}–{v['iqr_official'][1]:.0f} | "
            f"{v['iqr_other'][0]:.0f}–{v['iqr_other'][1]:.0f} |"
        )
    lines += [
        "",
        "## 与官方的域可分性 / 相似度",
        "",
        "| 对比 | 平衡准确率 | AUC | 长度对齐后准确率 | 到官方最近邻余弦（均值 / P95 / 最大） |",
        "| --- | ---: | ---: | ---: | --- |",
    ]
    for row in dom.itertuples():
        nnv = nn[row.official_vs]
        lines.append(
            f"| official vs {row.official_vs} | {row.bacc:.3f} | {row.auc:.3f} | "
            f"{row.bacc_length_matched:.3f} | {nnv[0]:.3f} / {nnv[1]:.3f} / {nnv[2]:.3f} |"
        )
    lines += [
        "",
        "## 官方文本的高权重词（TF-IDF + LR，official vs new400）",
        "",
        f"- 更像官方：{', '.join(off_words)}",
        f"- 更像 new400：{', '.join(new_words)}",
        "",
        "（official vs pool："
        f"官方侧 {', '.join(off_words_pool[:8])}；pool 侧 {', '.join(pool_words[:8])}）",
        "",
    ]
    (OUT / "report.md").write_text("\n".join(lines))
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    sys.exit(main())
