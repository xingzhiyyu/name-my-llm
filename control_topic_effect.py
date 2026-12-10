#!/usr/bin/env python3
"""Topic-controlled comparison: our GLM data vs the official rows.

Removes the topic confound three ways:

1. stratified  - compare only within matched topic cells (science / computing /
                 philosophy / creative), so both sides discuss the same kind of
                 subject;
2. style-only  - classifier sees only function words + punctuation + length +
                 formatting, no content words, so topic words cannot help;
3. same-prompt - the reconstructed official prompts (same 150 topics), already
                 generated with the length constraint (``low_len``), as the
                 strictest control.

Usage: .venv/bin/python control_topic_effect.py
Writes: artifacts/topic_control/{report.md,metrics.json}
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, hstack
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
from compare_batches_overview import ROOT, DS, GLM_MODELS, matrix, style_row  # noqa: E402

OUT = ROOT / "artifacts" / "topic_control"

OFFICIAL_TOPIC = {
    "physics": "science", "biology": "science", "chemistry": "science",
    "earth": "science", "psychology": "science",
    "mathematics": "computing", "computer science": "computing",
    "philosophy": "philosophy", "creative prose": "creative",
}


def official_frame() -> pd.DataFrame:
    rows = pd.read_csv(ROOT / "train.csv").rename(columns={"text": "response"})
    rows = rows[rows["model"].isin(GLM_MODELS)].copy()
    rows["prompt_id"] = rows["prompt_id"].astype(str)
    recon = pd.read_csv(DS / "prompts/train_recon/ntl_train_prompts_reconstructed.csv")[["prompt_id", "domain"]]
    recon["prompt_id"] = recon["prompt_id"].astype(str)
    rows = rows.merge(recon, on="prompt_id", how="left")
    rows["topic"] = rows["domain"].map(OFFICIAL_TOPIC)
    rows["side"] = "official"
    return rows


def new_topic_map() -> dict[str, str]:
    frames = []
    for f in ("prompts_new_100.csv", "prompts_new_200.csv"):
        path = Path.home() / "Documents/MiniMax/name-that-llm" / f
        frames.append(pd.read_csv(path)[["id", "topic"]])
    t = pd.concat(frames, ignore_index=True)
    t["prompt_id"] = t["id"].astype(str).str.replace(r"^p", "", regex=True)
    return dict(zip(t["prompt_id"], t["topic"]))


def our_frame(path: Path, topic_map: dict[str, str], side: str) -> pd.DataFrame:
    rows = pd.read_csv(path)
    rows = rows[rows["model"].isin(GLM_MODELS)].copy()
    rows["prompt_id"] = rows["prompt_id"].astype(str)
    rows["topic"] = rows["prompt_id"].map(topic_map)
    rows["side"] = side
    return rows


def style_matrix(train_texts, test_texts):
    """Function words + numeric style features only (no content words)."""
    def block(texts):
        tf = TfidfVectorizer(vocabulary=sorted(ENGLISH_STOP_WORDS),
                            token_pattern=r"(?u)\b\w+\b", sublinear_tf=True)
        X = tf.fit_transform(train_texts) if texts is train_texts else None
        return X

    vec = TfidfVectorizer(vocabulary=sorted(ENGLISH_STOP_WORDS),
                          token_pattern=r"(?u)\b\w+\b", sublinear_tf=True)
    Xtr_fw = vec.fit_transform(train_texts)
    Xte_fw = vec.transform(test_texts)

    num_cols = ["words", "sent_words", "ttr", "digits_per_k", "emdash_per_k",
                "semicolon_per_k", "colon_per_k", "comma_per_k", "question_per_k",
                "paren_per_k", "newlines", "markdown_any"]
    tr = pd.DataFrame([style_row(t) for t in train_texts])[num_cols].fillna(0.0)
    te = pd.DataFrame([style_row(t) for t in test_texts])[num_cols].fillna(0.0)
    tr["words"] = np.log1p(tr["words"])
    te["words"] = np.log1p(te["words"])
    tr["contractions_per_k"] = [
        len(__import__("re").findall(r"\b\w+'(?:t|s|re|ve|ll|d|m)\b", t)) * 1000 / max(len(t), 1)
        for t in train_texts]
    te["contractions_per_k"] = [
        len(__import__("re").findall(r"\b\w+'(?:t|s|re|ve|ll|d|m)\b", t)) * 1000 / max(len(t), 1)
        for t in test_texts]
    scaler = StandardScaler()
    return hstack([Xtr_fw, csr_matrix(scaler.fit_transform(tr))]).tocsr(), \
        hstack([Xte_fw, csr_matrix(scaler.transform(te))]).tocsr()


def cv_auc(a_texts, b_texts, mode="style", folds=5, seed=0):
    texts = list(a_texts) + list(b_texts)
    y = np.array([1] * len(a_texts) + [0] * len(b_texts))
    oof = np.zeros(len(texts))
    for tr, te in StratifiedKFold(folds, shuffle=True, random_state=seed).split(texts, y):
        if mode == "style":
            Xtr, Xte = style_matrix([texts[i] for i in tr], [texts[i] for i in te])
        else:
            Xtr, Xte = matrix([texts[i] for i in tr], [texts[i] for i in te])
        clf = LogisticRegression(C=1.0, max_iter=2000, class_weight="balanced").fit(Xtr, y[tr])
        oof[te] = clf.predict_proba(Xte)[:, 1]
    pred = (oof >= 0.5).astype(int)
    bacc = (pred[y == 1].mean() + 1 - pred[y == 0].mean()) / 2
    return float(bacc), float(roc_auc_score(y, oof))


def style_summary(frame: pd.DataFrame) -> dict:
    f = pd.DataFrame([style_row(t) for t in frame["response"]])
    return {
        "n": len(frame),
        "words": float(f["words"].mean()),
        "words_sd": float(f["words"].std()),
        "sent_words": float(f["sent_words"].mean()),
        "ttr": float(f["ttr"].mean()),
        "emdash_per_k": float(f["emdash_per_k"].mean()),
        "semicolon_per_k": float(f["semicolon_per_k"].mean()),
        "colon_per_k": float(f["colon_per_k"].mean()),
        "digits_per_k": float(f["digits_per_k"].mean()),
        "paren_per_k": float(f["paren_per_k"].mean()),
        "contractions": float(f["contractions"].mean()),
        "markdown": float(f["markdown_any"].mean()),
    }


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    off = official_frame()
    tmap = new_topic_map()
    ours = our_frame(DS / "glm/batches/glm_prompts_520_919.csv", tmap, "new400")
    washed = our_frame(DS / "glm/washed/glm_prompts_520_919_washed.csv", tmap, "washed400")

    recon_topic = dict(zip(
        pd.read_csv(DS / "prompts/train_recon/ntl_train_prompts_reconstructed.csv")["prompt_id"].astype(str),
        pd.read_csv(DS / "prompts/train_recon/ntl_train_prompts_reconstructed.csv")["domain"].map(OFFICIAL_TOPIC)))

    def recon_arm(path: Path, side: str) -> pd.DataFrame:
        frame = pd.read_csv(path)
        frame = frame[frame["model"].isin(GLM_MODELS)].copy()
        frame["prompt_id"] = frame["prompt_id"].astype(str)
        frame["topic"] = frame["prompt_id"].map(recon_topic)
        frame["side"] = side
        return frame

    low_len = recon_arm(DS / "glm/train_recon/glm_train_low_len.csv", "recon_low_len")
    jitter = recon_arm(DS / "glm/train_recon/glm_train_jitter.csv", "recon_jitter")

    cells = []
    for topic in ("science", "computing", "philosophy", "creative"):
        a = off[off["topic"] == topic]["response"].tolist()
        b = ours[ours["topic"] == topic]["response"].tolist()
        c = washed[washed["topic"] == topic]["response"].tolist()
        if len(a) < 20 or len(b) < 20:
            continue
        row = {"topic": topic, "official_n": len(a), "ours_n": len(b),
               "full_bacc": cv_auc(b, a, "full")[0], "full_auc": cv_auc(b, a, "full")[1],
               "style_bacc": cv_auc(b, a, "style")[0], "style_auc": cv_auc(b, a, "style")[1]}
        if len(c) >= 20:
            row["washed_style_bacc"], row["washed_style_auc"] = cv_auc(c, a, "style")
            row["washed_full_bacc"], row["washed_full_auc"] = cv_auc(c, a, "full")
        r = low_len[low_len["topic"] == topic]["response"].tolist()
        if len(r) >= 20:
            row["recon_style_bacc"], row["recon_style_auc"] = cv_auc(r, a, "style")
            row["recon_full_bacc"], row["recon_full_auc"] = cv_auc(r, a, "full")
        cells.append(row)
    cells = pd.DataFrame(cells)

    def plain_arm(path: Path) -> pd.DataFrame:
        frame = pd.read_csv(path)
        frame = frame[frame["model"].isin(GLM_MODELS)].copy()
        frame["prompt_id"] = frame["prompt_id"].astype(str)
        frame["topic"] = None
        frame["side"] = path.stem
        return frame

    old520 = plain_arm(DS / "glm/glm_all_prompts.csv")
    washed520 = plain_arm(DS / "glm/washed/glm_washed520.csv")

    # overall style-only, topic mix ignored
    overall = {
        "new400_vs_official_style": cv_auc(ours["response"].tolist(),
                                            off["response"].tolist(), "style"),
        "washed400_vs_official_style": cv_auc(washed["response"].tolist(),
                                               off["response"].tolist(), "style"),
        "new400_vs_official_full": cv_auc(ours["response"].tolist(),
                                           off["response"].tolist(), "full"),
        "washed400_vs_official_full": cv_auc(washed["response"].tolist(),
                                              off["response"].tolist(), "full"),
        "old520_vs_official_style": cv_auc(old520["response"].tolist(),
                                            off["response"].tolist(), "style"),
        "old520_vs_official_full": cv_auc(old520["response"].tolist(),
                                           off["response"].tolist(), "full"),
        "washed520_vs_official_style": cv_auc(washed520["response"].tolist(),
                                               off["response"].tolist(), "style"),
        "washed520_vs_official_full": cv_auc(washed520["response"].tolist(),
                                              off["response"].tolist(), "full"),
    }

    # same-prompt control
    same_prompt = {
        "recon_low_len_vs_official_style": cv_auc(low_len["response"].tolist(),
                                                   off["response"].tolist(), "style"),
        "recon_low_len_vs_official_full": cv_auc(low_len["response"].tolist(),
                                                  off["response"].tolist(), "full"),
    }

    styles = {name: style_summary(frame) for name, frame in
              (("official", off), ("new400", ours), ("washed400", washed),
               ("old520", old520), ("washed520", washed520),
               ("recon_low_len", low_len), ("recon_jitter", jitter))}

    metrics = {"cells": cells.to_dict(orient="records"), "overall": overall,
               "same_prompt": same_prompt, "style": styles}
    (OUT / "metrics.json").write_text(json.dumps(metrics, indent=2))

    lines = [
        "# 去掉题材影响后，我们的数据 vs 官方",
        "",
        "三种控制方式：① 只在同一题材格内比较；② 分类器只看虚词/标点/长度/格式（不看内容词）；",
        "③ 用与官方同题的 150 条重建 prompt（length 约束版）做最严格对照。",
        "",
        "## ① 同题材格内（AUC=0.5 表示分不开）",
        "",
        "| 题材 | 官方行数 | 我们行数 | 全特征 AUC | 仅文风 AUC | 洗后仅文风 AUC | **重建 150 仅文风 AUC** |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in cells.itertuples():
        washed_txt = f"{r.washed_style_auc:.3f}" if hasattr(r, "washed_style_auc") else "—"
        recon_txt = f"{r.recon_style_auc:.3f}" if hasattr(r, "recon_style_auc") else "—"
        lines.append(f"| {r.topic} | {r.official_n} | {r.ours_n} | {r.full_auc:.3f} | "
                     f"{r.style_auc:.3f} | {washed_txt} | {recon_txt} |")
    lines += [
        "",
        "## ② 整体只用文风特征（题材词已被排除）",
        "",
        "| 对比 | 平衡准确率 | AUC |",
        "| --- | ---: | ---: |",
    ]
    for name, (bacc, auc) in overall.items():
        label = "全特征" if name.endswith("full") else "仅文风"
        side = name.split("_vs_official")[0]
        lines.append(f"| {side} vs official（{label}） | {bacc:.3f} | {auc:.3f} |")
    lines += [
        "",
        "## ③ 同题对照（官方 150 条重建 prompt，加了长度约束）",
        "",
        "| 对比 | 平衡准确率 | AUC |",
        "| --- | ---: | ---: |",
    ]
    for name, (bacc, auc) in same_prompt.items():
        label = "全特征" if name.endswith("full") else "仅文风"
        lines.append(f"| recon(low_len) vs official（{label}） | {bacc:.3f} | {auc:.3f} |")
    lines += [
        "",
        "## 文风画像（同口径）",
        "",
        "| 指标 | official | new400 | washed400 | old520 | washed520 | recon_low_len | recon_jitter |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    keys = [("平均词数", "words", 1), ("词数标准差", "words_sd", 1),
            ("平均句长", "sent_words", 1), ("类符/形符比", "ttr", 3),
            ("破折号/千字符", "emdash_per_k", 2), ("分号/千字符", "semicolon_per_k", 2),
            ("冒号/千字符", "colon_per_k", 2), ("数字/千字符", "digits_per_k", 2),
            ("括号/千字符", "paren_per_k", 2), ("缩写次数", "contractions", 2),
            ("markdown 比例", "markdown", 3)]
    for label, key, nd in keys:
        lines.append(f"| {label} | " + " | ".join(
            f"{styles[s][key]:.{nd}f}" for s in
            ("official", "new400", "washed400", "old520", "washed520",
             "recon_low_len", "recon_jitter")) + " |")
    lines.append("")

    (OUT / "report.md").write_text("\n".join(lines))
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    sys.exit(main())
