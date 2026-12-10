#!/usr/bin/env python3
"""AUROC of glm-5.3 vs glm-5.3-flash classifiers across data arms.

For every arm (a CSV with prompt_id, model, response) reports:

* in-arm AUROC with prompt-grouped 5-fold CV (no prompt leakage),
* AUROC when trained on the arm and tested on the 300 official rows,
* AUROC when trained on the official rows and tested on the arm.

Same features everywhere: word 1-2gram + char_wb 3-5gram TF-IDF -> logistic
regression (class_weight balanced).

Usage: .venv/bin/python eval_auroc_arms.py [--arm name=path ...]
Writes: artifacts/auroc_arms/{report.md,metrics.json}
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

sys.path.insert(0, str(Path(__file__).resolve().parent))
from compare_batches_overview import GLM_MODELS, ROOT, DS, matrix  # noqa: E402

OUT = ROOT / "artifacts" / "auroc_arms"
LABEL = {"glm-5.3": 0, "glm-5.3-flash": 1}

DEFAULT_ARMS = {
    "washed150": DS / "glm/washed/glm_washed150.csv",
    "jitter": DS / "glm/train_recon/glm_train_jitter.csv",
    "low_len": DS / "glm/train_recon/glm_train_low_len.csv",
    "low_plain": DS / "glm/train_recon/glm_train_low.csv",
    "old520": DS / "glm/glm_all_prompts.csv",
    "new400": DS / "glm/batches/glm_prompts_520_919.csv",
}


def load_arm(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path)
    frame = frame[frame["model"].isin(GLM_MODELS)].copy()
    frame["prompt_id"] = frame["prompt_id"].astype(str)
    frame["response"] = frame["response"].astype(str)
    frame["y"] = frame["model"].map(LABEL)
    return frame.dropna(subset=["y"]).reset_index(drop=True)


def fit_predict(train: pd.DataFrame, test: pd.DataFrame) -> np.ndarray:
    Xtr, Xte = matrix(train["response"].tolist(), test["response"].tolist())
    clf = LogisticRegression(C=1.0, max_iter=2000, class_weight="balanced").fit(Xtr, train["y"])
    return clf.predict_proba(Xte)[:, 1]


def length_only_auc(frame: pd.DataFrame) -> float:
    y = frame["y"].to_numpy()
    n = frame["response"].str.split().str.len().to_numpy().reshape(-1, 1)
    groups = frame["prompt_id"].to_numpy()
    oof = np.zeros(len(frame))
    for tr, te in StratifiedGroupKFold(5, shuffle=True, random_state=0).split(n, y, groups):
        clf = LogisticRegression().fit(n[tr], y[tr])
        oof[te] = clf.predict_proba(n[te])[:, 1]
    return float(roc_auc_score(y, oof))


def cv_auroc(frame: pd.DataFrame) -> tuple[float, float, float]:
    y = frame["y"].to_numpy()
    groups = frame["prompt_id"].to_numpy()
    texts = frame["response"].tolist()
    oof = np.zeros(len(frame))
    for tr, te in StratifiedGroupKFold(5, shuffle=True, random_state=0).split(texts, y, groups):
        Xtr, Xte = matrix([texts[i] for i in tr], [texts[i] for i in te])
        clf = LogisticRegression(C=1.0, max_iter=2000, class_weight="balanced").fit(Xtr, y[tr])
        oof[te] = clf.predict_proba(Xte)[:, 1]
    return float(roc_auc_score(y, oof)), float(accuracy_score(y, (oof >= 0.5).astype(int))), oof


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", action="append", default=None, metavar="NAME=PATH")
    args = ap.parse_args()

    official = pd.read_csv(ROOT / "train.csv").rename(columns={"text": "response"})
    official = official[official["model"].isin(GLM_MODELS)].copy()
    official["prompt_id"] = official["prompt_id"].astype(str)
    official["response"] = official["response"].astype(str)
    official["y"] = official["model"].map(LABEL)

    arms = dict(DEFAULT_ARMS)
    for spec in args.arm or []:
        name, _, path = spec.partition("=")
        arms[name.strip()] = ROOT / path.strip()

    rows = []
    for name, path in arms.items():
        if not Path(path).exists():
            print(f"skip {name}: {path} missing", file=sys.stderr)
            continue
        frame = load_arm(Path(path))
        auc_cv, acc_cv, _ = cv_auroc(frame)
        auc_to_off = roc_auc_score(official["y"], fit_predict(frame, official))
        auc_from_off = roc_auc_score(frame["y"], fit_predict(official, frame))
        rows.append({"arm": name, "rows": len(frame), "prompts": frame["prompt_id"].nunique(),
                     "auc_cv": auc_cv, "acc_cv": acc_cv,
                     "auc_length_only": length_only_auc(frame),
                     "auc_to_official": auc_to_off, "auc_from_official": auc_from_off})
        print(f"{name:10s} n={len(frame):5d}  CV AUC {auc_cv:.3f}  acc {acc_cv:.3f}  "
              f"→official {auc_to_off:.3f}  official→ {auc_from_off:.3f}", flush=True)

    table = pd.DataFrame(rows)
    # official-only baseline
    auc_cv, acc_cv, _ = cv_auroc(official)
    table = pd.concat([table, pd.DataFrame([{
        "arm": "official", "rows": len(official), "prompts": official["prompt_id"].nunique(),
        "auc_cv": auc_cv, "acc_cv": acc_cv,
        "auc_length_only": length_only_auc(official),
        "auc_to_official": 1.0, "auc_from_official": 1.0}])], ignore_index=True)

    OUT.mkdir(parents=True, exist_ok=True)
    table.to_csv(OUT / "auroc.csv", index=False)
    (OUT / "metrics.json").write_text(json.dumps(table.to_dict(orient="records"), indent=2))

    lines = [
        "# glm-5.3 vs glm-5.3-flash：各数据臂的 AUROC",
        "",
        "特征统一为 word 1–2gram + char 3–5gram TF-IDF，逻辑回归（balanced）。",
        "CV 为 prompt 分组 5 折（同 prompt 不跨折，避免内容泄漏）。",
        "",
        "| 数据臂 | 行数 | prompt | 组内 CV AUC | 组内准确率 | 只用词数 AUC | 训练于该臂→官方 AUC | 训练于官方→该臂 AUC |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in table.itertuples():
        lines.append(f"| {r.arm} | {r.rows} | {r.prompts} | {r.auc_cv:.3f} | {r.acc_cv:.3f} | "
                     f"{r.auc_length_only:.3f} | "
                     f"{r.auc_to_official:.3f} | {r.auc_from_official:.3f} |")
    lines += [
        "",
        "AUC=0.5 为随机。组内 CV 高只说明这批数据内部可分；跨到官方才是能否迁移。",
        "",
    ]
    (OUT / "report.md").write_text("\n".join(lines))
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    sys.exit(main())
