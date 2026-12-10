#!/usr/bin/env python3
"""Compare the new 400-question batch (520-919) with the first 520 questions,
the open pool as a whole, and the competition training set.

Groups
------
* ``new400``  prompts 520-919: 400 prompts, 800 GLM rows (glm-5.3 / 5.3-flash)
* ``old520``  prompts 1-519:   520 prompts, 1,040 GLM rows (same two models)
* ``pool``    open pool v18:  245,586 rows / 17,671 prompts / 18 models
* ``train``   train.csv:      2,699 rows / 150 prompts / 18 models (no prompt text)

Measurements
------------
1. Response surface style (length, sentences, markdown, punctuation, TTR).
2. Prompt surface style (core length after removing the word-count instruction,
   question vs imperative, clause density).
3. Domain separability: TF-IDF + logistic regression, 5-fold CV, balanced
   accuracy and AUC, averaged over repeated subsamples (600 vs 600), with
   length-matched (100-140 words) and function-word-only variants.
4. Prompt novelty against the pool prompt bank (max cosine to any pool prompt).
5. Model-pair signal inside each self-made batch (prompt-grouped CV).
6. Cross-domain transfer: train the glm-5.3 vs glm-5.3-flash classifier on a
   self-made batch, test on held-out pool / train rows.

Usage:  .venv/bin/python compare_batches_overview.py
Writes: artifacts/batch_overview/{summary.md,metrics.json,*.csv}
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import hstack
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold

ROOT = Path(__file__).resolve().parent
DS = ROOT / "data_sources"
OUT = ROOT / "artifacts" / "batch_overview"
GLM_MODELS = ("glm-5.3", "glm-5.3-flash")
REPEATS = 3
PAIR_N = 600

LENGTH_SPEC = re.compile(
    r"\s*(?:Answer in one self-contained paragraph of roughly|Write in about|Write in)"
    r"[^.]*?words[^.]*\.\s*$",
    re.I,
)


def collapse(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def strip_spec(prompt: str) -> str:
    return collapse(LENGTH_SPEC.sub("", str(prompt)))


# ------------------------------------------------------------------ style blocks
PUNCT = {"emdash": r"\u2014|--", "semicolon": r";", "colon": r":", "comma": r",",
         "question": r"\?", "exclaim": r"!", "paren": r"\("}


def style_row(text: str) -> dict:
    text = str(text)
    words = text.split()
    nw, nchars = max(len(words), 1), max(len(text), 1)
    toks = re.findall(r"[A-Za-z']+", text.lower())
    sentences = [s for s in re.split(r"[.!?]+(?:\s|$)", text) if s.strip()]
    row = {
        "words": len(words),
        "sent_words": float(np.mean([len(s.split()) for s in sentences])) if sentences else np.nan,
        "ttr": len(set(toks)) / len(toks) if toks else np.nan,
        "newlines": text.count("\n"),
        "bullets": len(re.findall(r"(?m)^\s*(?:[-*+\u2022]|\d+[.)])\s+", text)),
        "headings": len(re.findall(r"(?m)^#{1,6}\s", text)),
        "bold": len(re.findall(r"\*\*[^*]+\*\*", text)),
        "digits_per_k": sum(c.isdigit() for c in text) * 1000 / nchars,
        "upper_ratio": sum(c.isupper() for c in text) / nchars,
        "i_rate": len(re.findall(r"\b(?:I|I'm|I've|my|me|we|our)\b", text)) / nw,
        "you_rate": len(re.findall(r"\b(?:you|your)\b", text, re.I)) / nw,
        "contractions": len(re.findall(r"\b\w+'(?:t|s|re|ve|ll|d|m)\b", text)),
    }
    for name, pat in PUNCT.items():
        row[f"{name}_per_k"] = len(re.findall(pat, text)) * 1000 / nchars
    row["markdown_any"] = 1 if (row["bullets"] or row["headings"] or row["bold"]) else 0
    return row


PROMPT_VERBS = ("explain|describe|compare|analyse|analyze|evaluate|assess|propose|design|"
                "diagnose|identify|discuss|argue|recommend|develop|outline|justify|"
                "critique|examine|consider|write|draft|summarize|summarise")


def prompt_row(prompt: str) -> dict:
    core = strip_spec(prompt)
    words = core.split()
    toks = re.findall(r"[A-Za-z']+", core.lower())
    return {
        "words_raw": len(str(prompt).split()),
        "words_core": len(words),
        "ttr_core": len(set(toks)) / len(toks) if toks else np.nan,
        "ends_question": int(core.rstrip().endswith("?")),
        "starts_verb": int(bool(re.match(rf"^(?:{PROMPT_VERBS})\b", core, re.I))),
        "second_person": len(re.findall(r"\b(?:you|your)\b", core, re.I)) / max(len(words), 1),
        "clauses": len(re.findall(r",|;| and | but | while ", core)),
        "numbers": len(re.findall(r"\d+", core)),
    }


# ---------------------------------------------------------------------- loaders
def build_groups():
    new_p = pd.read_csv(DS / "prompts/batches/ntl_prompts_520_919.csv")
    new_r = pd.read_csv(DS / "glm/batches/glm_prompts_520_919.csv")
    old_p = pd.concat([pd.read_csv(DS / f"prompts/batches/ntl_prompts_{n}.csv")
                       for n in ("120_219", "220_319", "320_519")], ignore_index=True)
    # p001-p120: prompt text was never stored, only the 240 GLM rows.
    old_r = pd.concat([pd.read_csv(DS / "glm/batches/glm_prompt_bank.csv")] +
                      [pd.read_csv(DS / f"glm/batches/glm_prompts_{n}.csv")
                       for n in ("120_219", "220_319", "320_519")], ignore_index=True)
    for frame in (new_p, old_p):
        frame["prompt_id"] = frame["prompt_id"].astype(str)
        frame["core"] = frame["prompt"].map(strip_spec)
    for frame in (new_r, old_r):
        frame["prompt_id"] = frame["prompt_id"].astype(str)
    return new_p, new_r, old_p, old_r


def load_pool():
    pool = pd.read_parquet(DS / "open_pool/v18/ntl_open_pool.parquet",
                           columns=["text", "model"])
    pool = pool.drop_duplicates(subset=["text"]).rename(columns={"text": "response"})
    prompts = pd.read_parquet(DS / "open_pool/v18/prompts.parquet")
    return pool, prompts


def load_train():
    train = pd.read_csv(ROOT / "train.csv").rename(columns={"text": "response"})
    return train


# ------------------------------------------------------------------ classifiers
def matrix(tr_texts, te_texts, mode="full"):
    if mode == "funcwords":
        v = TfidfVectorizer(vocabulary=sorted(ENGLISH_STOP_WORDS),
                            token_pattern=r"(?u)\b\w+\b", sublinear_tf=True)
        return v.fit_transform(tr_texts), v.transform(te_texts)
    w = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=40_000, sublinear_tf=True)
    c = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=2,
                        max_features=40_000, sublinear_tf=True)
    return (hstack([w.fit_transform(tr_texts), c.fit_transform(tr_texts)]).tocsr(),
            hstack([w.transform(te_texts), c.transform(te_texts)]).tocsr())


def cv_domain(a, b, mode="full", folds=5, seed=0):
    texts = list(a) + list(b)
    y = np.array([1] * len(a) + [0] * len(b))
    oof = np.zeros(len(texts))
    for tr, te in StratifiedKFold(folds, shuffle=True, random_state=seed).split(texts, y):
        Xtr, Xte = matrix([texts[i] for i in tr], [texts[i] for i in te], mode)
        clf = LogisticRegression(C=1.0, max_iter=2000, class_weight="balanced").fit(Xtr, y[tr])
        oof[te] = clf.predict_proba(Xte)[:, 1]
    pred = (oof >= 0.5).astype(int)
    bacc = (pred[y == 1].mean() + 1 - pred[y == 0].mean()) / 2
    return float(bacc), float(roc_auc_score(y, oof))


def compare(a: pd.Series, b: pd.Series, mode="full", paired=True):
    """Average CV balanced accuracy over REPEATS random subsamples."""
    rng = np.random.default_rng(0)
    a_clean = a.dropna().astype(str).to_numpy()
    b_clean = b.dropna().astype(str).to_numpy()
    scores = []
    for rep in range(REPEATS):
        aa = rng.choice(a_clean, min(PAIR_N, len(a_clean)), replace=False)
        bb = rng.choice(b_clean, min(PAIR_N, len(b_clean)), replace=False)
        scores.append(cv_domain(aa, bb, mode, seed=rep))
    arr = np.array(scores)
    return {
        "balanced_acc": float(arr[:, 0].mean()),
        "balanced_acc_sd": float(arr[:, 0].std()),
        "auc": float(arr[:, 1].mean()),
        "runs": scores,
    }


def model_signal(responses: pd.DataFrame):
    y = (responses["model"] == "glm-5.3-flash").astype(int).to_numpy()
    groups = responses["prompt_id"].to_numpy()
    texts = responses["response"].astype(str).tolist()
    accs = []
    for tr, te in StratifiedGroupKFold(5, shuffle=True, random_state=0).split(texts, y, groups):
        Xtr, Xte = matrix([texts[i] for i in tr], [texts[i] for i in te])
        clf = LogisticRegression(C=1.0, max_iter=2000, class_weight="balanced").fit(Xtr, y[tr])
        accs.append(float((clf.predict(Xte) == y[te]).mean()))
    return float(np.mean(accs)), float(np.std(accs)), accs


def transfer(train_frame, test_frame, model_test=False):
    ytr = (train_frame["model"] == "glm-5.3-flash").astype(int).to_numpy()
    yte = (test_frame["model"] == "glm-5.3-flash").astype(int).to_numpy()
    Xtr, Xte = matrix(train_frame["response"].astype(str).tolist(),
                      test_frame["response"].astype(str).tolist())
    clf = LogisticRegression(C=1.0, max_iter=2000, class_weight="balanced").fit(Xtr, ytr)
    return float((clf.predict(Xte) == yte).mean())


def prompt_novelty(prompts, pool_prompts):
    wv = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)
    P = wv.fit_transform(pool_prompts)
    Q = wv.transform(prompts)
    sims = (Q @ P.T).toarray()
    sims /= np.maximum(np.outer(np.sqrt(Q.multiply(Q).sum(1)).A.ravel(),
                                np.sqrt(P.multiply(P).sum(1)).A.ravel()), 1e-9)
    best = sims.argmax(1)
    return sims.max(1), best


# ------------------------------------------------------------------ report text
def fmt(x, nd=3):
    return f"{x:.{nd}f}"


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    new_p, new_r, old_p, old_r = build_groups()
    pool, pool_prompts = load_pool()
    train = load_train()
    pool_glm = pool[pool["model"].isin(GLM_MODELS)]

    groups_r = {"new400": new_r, "old520": old_r, "train": train,
                "pool_glm": pool_glm, "pool_all": pool}
    groups_p = {"new400": new_p["core"], "old520": old_p["core"],
                "pool": pool_prompts["prompt_text"]}

    # 1-2 style ---------------------------------------------------------------
    style_r = []
    for name, frame in groups_r.items():
        rows = pd.DataFrame([style_row(t) for t in frame["response"] if str(t).strip()])
        rec = {"group": name, "n": len(rows)}
        for col in rows.columns:
            rec[f"{col}_mean"] = float(rows[col].mean())
            rec[f"{col}_median"] = float(rows[col].median())
        style_r.append(rec)
    style_r = pd.DataFrame(style_r)

    style_p = []
    for name, texts in groups_p.items():
        rows = pd.DataFrame([prompt_row(t) for t in texts])
        rec = {"group": name, "n": len(rows)}
        for col in rows.columns:
            rec[f"{col}_mean"] = float(rows[col].mean())
            rec[f"{col}_median"] = float(rows[col].median())
        style_p.append(rec)
    style_p = pd.DataFrame(style_p)

    # 3 domain separability ---------------------------------------------------
    domain_rows = []
    specs = [
        ("new400", new_r["response"], "old520", old_r["response"]),
        ("new400", new_r["response"], "pool_glm", pool_glm["response"]),
        ("new400", new_r["response"], "train", train["response"]),
        ("old520", old_r["response"], "pool_glm", pool_glm["response"]),
        ("old520", old_r["response"], "train", train["response"]),
        ("pool_glm", pool_glm["response"], "train", train["response"]),
    ]
    for na, a, nb, b in specs:
        full = compare(a, b, "full")
        fw = compare(a, b, "funcwords")
        domain_rows.append({"a": na, "b": nb,
                            "bacc": full["balanced_acc"], "bacc_sd": full["balanced_acc_sd"],
                            "auc": full["auc"],
                            "bacc_funcwords": fw["balanced_acc"], "runs": full["runs"]})
    domain = pd.DataFrame(domain_rows)

    # length-matched
    lm_rows = []
    for na, a, nb, b in specs:
        a_lm = a[a.astype(str).str.split().str.len().between(100, 140)]
        b_lm = b[b.astype(str).str.split().str.len().between(100, 140)]
        if len(a_lm) < 120 or len(b_lm) < 120:
            continue
        res = compare(a_lm, b_lm, "full")
        lm_rows.append({"a": na, "b": nb, "n_a": len(a_lm), "n_b": len(b_lm),
                        "bacc": res["balanced_acc"], "auc": res["auc"]})
    lm = pd.DataFrame(lm_rows)

    # prompt separability
    p_rows = []
    rng = np.random.default_rng(0)
    for na, a, nb, b in [("new400", new_p["core"], "old520", old_p["core"]),
                         ("new400", new_p["core"], "pool", pool_prompts["prompt_text"]),
                         ("old520", old_p["core"], "pool", pool_prompts["prompt_text"])]:
        aa = rng.choice(a.to_numpy(), min(500, len(a)), replace=False)
        bb = rng.choice(b.to_numpy(), min(500, len(b)), replace=False)
        bacc, auc = cv_domain(aa, bb, "full", seed=0)
        p_rows.append({"a": na, "b": nb, "bacc": bacc, "auc": auc})
    p_domain = pd.DataFrame(p_rows)

    # 4 prompt novelty --------------------------------------------------------
    nov_new, best_new = prompt_novelty(new_p["core"].tolist(),
                                       pool_prompts["prompt_text"].tolist())
    nov_old, best_old = prompt_novelty(old_p["core"].tolist(),
                                       pool_prompts["prompt_text"].tolist())
    pool_txt = pool_prompts["prompt_text"].to_numpy()
    novelty = {
        name: {"mean": float(n.mean()), "p50": float(np.median(n)),
               "p90": float(np.quantile(n, 0.9)), "above_0.8": float((n > 0.8).mean())}
        for name, n in (("new400", nov_new), ("old520", nov_old))
    }

    # 5 model signal ----------------------------------------------------------
    sig = pd.DataFrame([
        {"group": "new400", "acc": model_signal(new_r)[0], "sd": model_signal(new_r)[1]},
        {"group": "old520", "acc": model_signal(old_r)[0], "sd": model_signal(old_r)[1]},
    ])

    # 6 transfer --------------------------------------------------------------
    pool_test = pool_glm.sample(1500, random_state=7)
    train_test = train.sample(800, random_state=7)
    transfer_rows = [
        {"train_on": "new400", "test_on": "pool_glm", "acc": transfer(new_r, pool_test)},
        {"train_on": "old520", "test_on": "pool_glm", "acc": transfer(old_r, pool_test)},
        {"train_on": "new400+old520", "test_on": "pool_glm",
         "acc": transfer(pd.concat([new_r, old_r]), pool_test)},
        {"train_on": "pool_glm", "test_on": "pool_glm", "acc": transfer(
            pool_glm.sample(800, random_state=3), pool_glm.sample(1500, random_state=9))},
        {"train_on": "new400", "test_on": "train", "acc": transfer(new_r, train_test)},
        {"train_on": "old520", "test_on": "train", "acc": transfer(old_r, train_test)},
        {"train_on": "pool_glm", "test_on": "train", "acc": transfer(
            pool_glm.sample(800, random_state=3), train_test)},
    ]
    transfer_df = pd.DataFrame(transfer_rows)

    # ------------------------------------------------------------------- write
    style_r.to_csv(OUT / "style_responses.csv", index=False)
    style_p.to_csv(OUT / "style_prompts.csv", index=False)
    domain.to_csv(OUT / "domain_pairs.csv", index=False)
    lm.to_csv(OUT / "domain_pairs_length_matched.csv", index=False)
    p_domain.to_csv(OUT / "domain_pairs_prompts.csv", index=False)
    sig.to_csv(OUT / "model_signal.csv", index=False)
    transfer_df.to_csv(OUT / "transfer.csv", index=False)
    metrics = {
        "counts": {
            "new400": {"prompts": len(new_p), "responses": len(new_r)},
            "old520": {"prompts": len(old_p), "responses": len(old_r)},
            "pool": {"prompts": len(pool_prompts), "responses": len(pool)},
            "pool_glm": {"responses": len(pool_glm)},
            "train": {"prompts": int(train["prompt_id"].nunique()), "responses": len(train)},
        },
        "domain_pairs": domain.drop(columns=["runs"]).to_dict(orient="records"),
        "domain_pairs_length_matched": lm.to_dict(orient="records"),
        "domain_pairs_prompts": p_domain.to_dict(orient="records"),
        "prompt_novelty": novelty,
        "model_signal": sig.to_dict(orient="records"),
        "transfer": transfer_df.to_dict(orient="records"),
        "examples": [
            {"new_prompt": new_p["core"].iloc[i], "closest_pool": pool_txt[best_new[i]],
             "sim": float(nov_new[i])}
            for i in np.argsort(-nov_new)[:6]
        ],
    }
    (OUT / "metrics.json").write_text(json.dumps(metrics, indent=2))

    # summary.md ------------------------------------------------------------
    prec = {"words_mean": 1, "words_median": 1, "sent_words_mean": 1, "ttr_mean": 3,
            "markdown_any_mean": 3, "bullets_mean": 3, "emdash_per_k_mean": 2,
            "semicolon_per_k_mean": 2, "comma_per_k_mean": 1, "digits_per_k_mean": 2,
            "contractions_mean": 2, "i_rate_mean": 3, "you_rate_mean": 3}

    def row(label, col):
        return "| " + label + " | " + " | ".join(
            fmt(style_r.set_index("group").loc[g, col], prec.get(col, 2)) for g in
            ("new400", "old520", "train", "pool_glm", "pool_all")) + " |"

    s = style_r.set_index("group")
    lines = [
        "# 批次对比：新 400 题（520–919） vs 前 520 题 vs pool vs trainset",
        "",
        "生成脚本：`compare_batches_overview.py`；明细见同目录 CSV / metrics.json。",
        "",
        "## 规模",
        "",
        "| 组 | prompt 数 | 响应行数 | 模型数 |",
        "| --- | ---: | ---: | ---: |",
        f"| new400 | {len(new_p)} | {len(new_r)} | 2 |",
        f"| old520 | 520（400 有题面） | {len(old_r)} | 2 |",
        f"| pool | {len(pool_prompts)} | {len(pool)} | {pool['model'].nunique()} |",
        f"| train | {train['prompt_id'].nunique()} | {len(train)} | {train['model'].nunique()} |",
        "",
        "## 响应文风",
        "",
        "| 指标 | new400 | old520 | train | pool(GLM) | pool(全部) |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
        row("平均词数", "words_mean"),
        row("词数中位数", "words_median"),
        row("平均句长(词)", "sent_words_mean"),
        row("类符/形符比", "ttr_mean"),
        row("markdown 比例", "markdown_any_mean"),
        row("项目符号数", "bullets_mean"),
        row("破折号/千字符", "emdash_per_k_mean"),
        row("分号/千字符", "semicolon_per_k_mean"),
        row("逗号/千字符", "comma_per_k_mean"),
        row("数字/千字符", "digits_per_k_mean"),
        row("缩写数", "contractions_mean"),
        row("第一人称率", "i_rate_mean"),
        row("第二人称率", "you_rate_mean"),
        "",
        "## 题面文风",
        "",
        "| 指标 | new400 | old520 | pool |",
        "| --- | ---: | ---: | ---: |",
        "| prompt 词数（去字数要求后） | "
        + " | ".join(fmt(style_p.set_index("group").loc[g, "words_core_mean"], 1)
                    for g in ("new400", "old520", "pool")) + " |",
        "| 以问号结尾 | "
        + " | ".join(fmt(style_p.set_index("group").loc[g, "ends_question_mean"], 3)
                    for g in ("new400", "old520", "pool")) + " |",
        "| 以动词开头 | "
        + " | ".join(fmt(style_p.set_index("group").loc[g, "starts_verb_mean"], 3)
                    for g in ("new400", "old520", "pool")) + " |",
        "| 分句数 | "
        + " | ".join(fmt(style_p.set_index("group").loc[g, "clauses_mean"], 2)
                    for g in ("new400", "old520", "pool")) + " |",
        "",
        "## 域分类（5 折，600 vs 600，重复 3 次）",
        "",
        "| A vs B | 平衡准确率 | AUC | 仅虚词特征 | 长度对齐后(100–140 词) |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for _, r in domain.iterrows():
        lm_hit = lm[(lm.a == r.a) & (lm.b == r.b)]
        lm_txt = fmt(lm_hit.bacc.iloc[0], 3) if len(lm_hit) else "—"
        lines.append(
            f"| {r.a} vs {r.b} | {fmt(r.bacc)} ± {fmt(r.bacc_sd)} | {fmt(r.auc)} "
            f"| {fmt(r.bacc_funcwords)} | {lm_txt} |"
        )
    lines += [
        "",
        "## 题面域分类",
        "",
        "| A vs B | 平衡准确率 | AUC |",
        "| --- | ---: | ---: |",
    ]
    for _, r in p_domain.iterrows():
        lines.append(f"| {r.a} vs {r.b} | {fmt(r.bacc)} | {fmt(r.auc)} |")
    lines += [
        "",
        "## 题面相对 pool 题库的新颖度（最大余弦相似度）",
        "",
        "| 组 | 平均 | 中位数 | P90 | >0.8 占比 |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for name in ("new400", "old520"):
        n = novelty[name]
        lines.append(f"| {name} | {fmt(n['mean'])} | {fmt(n['p50'])} | {fmt(n['p90'])} | "
                     f"{fmt(n['above_0.8'], 3)} |")
    lines += [
        "",
        "## 模型对信号（prompt 分组 5 折）",
        "",
        "| 组 | 准确率 | 标准差 |",
        "| --- | ---: | ---: |",
    ]
    for _, r in sig.iterrows():
        lines.append(f"| {r.group} | {fmt(r.acc)} | {fmt(r.sd)} |")
    lines += [
        "",
        "## 迁移：在自制数据上训练，在真实数据上测试",
        "",
        "| 训练于 | 测试于 | 准确率 |",
        "| --- | --- | ---: |",
    ]
    for _, r in transfer_df.iterrows():
        lines.append(f"| {r.train_on} | {r.test_on} | {fmt(r.acc)} |")
    lines.append("")
    (OUT / "summary.md").write_text("\n".join(lines))

    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    sys.exit(main())
