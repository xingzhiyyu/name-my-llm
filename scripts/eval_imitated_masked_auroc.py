#!/usr/bin/env python3
"""Evaluate AUROC by category between POS-masked imitated 200 GLM responses and train.csv."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from scipy.sparse import hstack

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from compare_batches_overview import GLM_MODELS, style_row  # noqa: E402

OUT_DIR = ROOT / "artifacts" / "imitated_200_masked"
IM_MASKED = OUT_DIR / "glm_imitated_200_masked.csv"
TR_MASKED = OUT_DIR / "train_masked.csv"
IM_META = ROOT / "data_sources" / "prompts/imitated/ntl_prompts_imitated_200_jitter_glm_meta.csv"
TR_RECON = ROOT / "data_sources" / "prompts/train_recon/ntl_train_prompts_reconstructed.csv"


def tfidf_matrix(tr_texts: list[str], te_texts: list[str]):
    # Keep [NOUN]/[VERB]/[ADJ] bracket tokens intact via custom token pattern
    w = TfidfVectorizer(
        ngram_range=(1, 2),
        token_pattern=r"(?u)\[[A-Z]+\]|\b\w+\b",
        min_df=2,
        max_features=40_000,
        sublinear_tf=True,
    )
    c = TfidfVectorizer(
        analyzer="char_wb",
        ngram_range=(3, 5),
        min_df=2,
        max_features=40_000,
        sublinear_tf=True,
    )
    return (
        hstack([w.fit_transform(tr_texts), c.fit_transform(tr_texts)]).tocsr(),
        hstack([w.transform(te_texts), c.transform(te_texts)]).tocsr(),
    )


def domain_drift_auroc(ours_texts: list[str], train_texts: list[str], seeds=(0, 1, 2)) -> dict:
    texts = list(ours_texts) + list(train_texts)
    y = np.array([1] * len(ours_texts) + [0] * len(train_texts))
    aucs, baccs = [], []
    for seed in seeds:
        oof = np.zeros(len(texts))
        for tr, te in StratifiedKFold(5, shuffle=True, random_state=seed).split(texts, y):
            Xtr, Xte = tfidf_matrix([texts[i] for i in tr], [texts[i] for i in te])
            clf = LogisticRegression(C=1.0, max_iter=2000, class_weight="balanced").fit(Xtr, y[tr])
            oof[te] = clf.predict_proba(Xte)[:, 1]
        pred = (oof >= 0.5).astype(int)
        bacc = (pred[y == 1].mean() + 1 - pred[y == 0].mean()) / 2
        aucs.append(float(roc_auc_score(y, oof)))
        baccs.append(float(bacc))
    return {
        "n_ours": len(ours_texts),
        "n_train": len(train_texts),
        "auroc_mean": float(np.mean(aucs)),
        "auroc_std": float(np.std(aucs)),
        "bacc_mean": float(np.mean(baccs)),
    }


def glm_pair_metrics(frame: pd.DataFrame, text_col: str) -> tuple[float, float, float]:
    y = (frame["model"] == "glm-5.3-flash").astype(int).to_numpy()
    groups = frame["prompt_id"].to_numpy()
    texts = frame[text_col].astype(str).tolist()
    oof = np.zeros(len(frame))
    for tr, te in StratifiedGroupKFold(5, shuffle=True, random_state=0).split(texts, y, groups):
        Xtr, Xte = tfidf_matrix([texts[i] for i in tr], [texts[i] for i in te])
        clf = LogisticRegression(C=1.0, max_iter=2000, class_weight="balanced").fit(Xtr, y[tr])
        oof[te] = clf.predict_proba(Xte)[:, 1]
    return (
        float(roc_auc_score(y, oof)),
        float(accuracy_score(y, (oof >= 0.5).astype(int))),
        float("nan"),
    )


def transfer_pair_auroc(tr_df: pd.DataFrame, te_df: pd.DataFrame, text_col: str) -> float:
    ytr = (tr_df["model"] == "glm-5.3-flash").astype(int).to_numpy()
    yte = (te_df["model"] == "glm-5.3-flash").astype(int).to_numpy()
    Xtr, Xte = tfidf_matrix(tr_df[text_col].astype(str).tolist(), te_df[text_col].astype(str).tolist())
    clf = LogisticRegression(C=1.0, max_iter=2000, class_weight="balanced").fit(Xtr, ytr)
    return float(roc_auc_score(yte, clf.predict_proba(Xte)[:, 1]))


def main() -> int:
    im = pd.read_csv(IM_MASKED)
    tr = pd.read_csv(TR_MASKED)
    im_meta = pd.read_csv(IM_META)[["prompt_id", "domain", "task_type"]]
    tr_rec = pd.read_csv(TR_RECON)[["prompt_id", "domain", "task_type"]]
    im["prompt_id"] = im["prompt_id"].astype(str)
    tr["prompt_id"] = tr["prompt_id"].astype(str)
    im_meta["prompt_id"] = im_meta["prompt_id"].astype(str)
    tr_rec["prompt_id"] = tr_rec["prompt_id"].astype(str)

    im = im.merge(im_meta, on="prompt_id", how="left")
    tr = tr.merge(tr_rec, on="prompt_id", how="left")

    tr_glm = tr[tr["model"].isin(GLM_MODELS)].copy()

    # 1. Domain-drift AUROC by model class (glm-5.3, glm-5.3-flash, combined GLM) on masked AND raw
    by_model = []
    for variant, col in [("masked", "text_masked"), ("raw", "text_raw")]:
        for model_name in [*GLM_MODELS, "glm_combined"]:
            if model_name == "glm_combined":
                a = im[col].tolist()
                b = tr_glm[col].tolist()
            else:
                a = im[im["model"] == model_name][col].tolist()
                b = tr_glm[tr_glm["model"] == model_name][col].tolist()
            res = domain_drift_auroc(a, b)
            res["variant"] = variant
            res["category"] = model_name
            by_model.append(res)

    # 2. Domain-drift AUROC vs every individual model in train.csv (all 18 classes) on masked text
    by_all_train_models = []
    for tr_model, grp in tr.groupby("model"):
        # Compare our combined GLM (or matching model) vs each train.csv model
        res_comb = domain_drift_auroc(im["text_masked"].tolist(), grp["text_masked"].tolist(), seeds=(0,))
        res_comb["train_model"] = tr_model
        by_all_train_models.append(res_comb)

    # 3. Domain-drift AUROC by prompt domain category (masked, GLM rows)
    by_domain = []
    for dom in sorted(tr_glm["domain"].dropna().unique()):
        a = im[im["domain"] == dom]["text_masked"].tolist()
        b = tr_glm[tr_glm["domain"] == dom]["text_masked"].tolist()
        if len(a) >= 10 and len(b) >= 10:
            res = domain_drift_auroc(a, b)
            res["domain"] = dom
            by_domain.append(res)

    # 4. glm-5.3 vs glm-5.3-flash classification AUROC (raw vs masked)
    pair_cls = []
    for variant, col in [("masked", "text_masked"), ("raw", "text_raw")]:
        auc_im, acc_im, _ = glm_pair_metrics(im, col)
        auc_tr, acc_tr, _ = glm_pair_metrics(tr_glm, col)
        pair_cls.append({
            "variant": variant,
            "ours_cv_auroc": auc_im,
            "ours_cv_acc": acc_im,
            "official_cv_auroc": auc_tr,
            "official_cv_acc": acc_tr,
            "ours_to_official_auroc": transfer_pair_auroc(im, tr_glm, col),
            "official_to_ours_auroc": transfer_pair_auroc(tr_glm, im, col),
        })

    # 5. Surface style & length comparison on raw responses
    im_words = im["text_raw"].str.split().str.len().to_numpy()
    tr_words = tr_glm["text_raw"].str.split().str.len().to_numpy()
    ks = ks_2samp(tr_words, im_words)

    def summarize(df: pd.DataFrame) -> dict:
        st = pd.DataFrame([style_row(t) for t in df["text_raw"]])
        return {
            "n": len(df),
            "words_mean": float(st["words"].mean()),
            "words_median": float(st["words"].median()),
            "words_std": float(st["words"].std()),
            "markdown_any": float(st["markdown_any"].mean()),
            "newlines": float(st["newlines"].mean()),
            "emdash_per_k": float(st["emdash_per_k"].mean()),
            "digits_per_k": float(st["digits_per_k"].mean()),
            "ttr_mean": float(st["ttr"].mean()),
        }

    metrics = {
        "by_model_drift": by_model,
        "by_domain_drift_masked": by_domain,
        "vs_all_18_train_models_masked": by_all_train_models,
        "glm_pair_classification": pair_cls,
        "word_count_ks": {"stat": float(ks.statistic), "p": float(ks.pvalue)},
        "style_summary": {"ours_glm": summarize(im), "official_glm": summarize(tr_glm)},
    }
    (OUT_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2, ensure_ascii=False))

    lines = [
        "# 仿写 200 条提示词 GLM 回复（实义词遮罩后）vs train.csv 按类别 AUROC",
        "",
        "## 1. 分布漂移检测 AUROC（按模型类别：仿写 200 题 GLM 回复 vs train.csv 同类别）",
        "",
        "| 文本形态 | 类别 | 仿写行数 | train.csv 行数 | 5折 AUROC (3种子均值±sd) | 平衡准确率 |",
        "| --- | --- | ---: | ---: | ---: | ---: |",
    ]
    for r in by_model:
        lines.append(
            f"| {r['variant']} | {r['category']} | {r['n_ours']} | {r['n_train']} | "
            f"{r['auroc_mean']:.4f} ± {r['auroc_std']:.4f} | {r['bacc_mean']:.4f} |"
        )
    lines += [
        "",
        "## 2. 实义词遮罩后按提示词领域类别（domain）的分布漂移 AUROC（GLM 两类合并）",
        "",
        "| 领域 (domain) | 仿写行数 | train.csv 行数 | 5折 AUROC (3种子均值±sd) | 平衡准确率 |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for r in by_domain:
        lines.append(
            f"| {r['domain']} | {r['n_ours']} | {r['n_train']} | "
            f"{r['auroc_mean']:.4f} ± {r['auroc_std']:.4f} | {r['bacc_mean']:.4f} |"
        )
    lines += [
        "",
        "## 3. glm-5.3 vs glm-5.3-flash 模型二分类 AUROC（组内 CV 与跨集迁移）",
        "",
        "| 文本形态 | 仿写组内 CV AUROC | 官方组内 CV AUROC | 仿写→官方 AUROC | 官方→仿写 AUROC |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for r in pair_cls:
        lines.append(
            f"| {r['variant']} | {r['ours_cv_auroc']:.4f} | {r['official_cv_auroc']:.4f} | "
            f"{r['ours_to_official_auroc']:.4f} | {r['official_to_ours_auroc']:.4f} |"
        )
    lines += [
        "",
        "## 4. 实义词遮罩后仿写 GLM 整体 vs train.csv 全部 18 个模型类别",
        "",
        "| train.csv 模型类别 | train.csv 行数 | 5折 AUROC | 平衡准确率 |",
        "| --- | ---: | ---: | ---: |",
    ]
    for r in sorted(by_all_train_models, key=lambda x: x["auroc_mean"]):
        lines.append(
            f"| {r['train_model']} | {r['n_train']} | {r['auroc_mean']:.4f} | {r['bacc_mean']:.4f} |"
        )

    report_text = "\n".join(lines) + "\n"
    (OUT_DIR / "report.md").write_text(report_text)
    print(report_text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
