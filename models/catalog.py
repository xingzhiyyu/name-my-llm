"""Build local model aliases and a reversible catalog without moving weights."""

from pathlib import Path
import argparse, json, os, re

D = Path(__file__).resolve().parent
ROOT = D.parent
K = "kaggle_submission/"
A = "artifacts/"
M = A + "qlora_open_pool/carrot/mean/"
G = A + "gemma4_12b_"
B = A + "modernbert_large/runs/20261212_mbert_large_200k/"
H = A + "glm_two_stage/pool_logistic/"
C = "https://www.kaggle.com/datasets/xingzhiyu111/name-that-llm-"
entries = []


def add(name, old, path, correct=None, note="", n=540):
    entries.append(
        dict(
            name=name,
            old=old,
            path=path,
            correct=correct,
            total=n if correct is not None else None,
            note=note,
            id=re.sub("[^a-z0-9]+", "-", name.lower()),
        )
    )


def family(name, *rows, n=540):
    assert len(rows) <= 4
    assert all(a[2] <= b[2] for a, b in zip(rows, rows[1:]))
    for suffix, row in zip(["", " Plus", " Pro", " Max"], rows):
        add(name + suffix, *row, n=n)


family(
    "Linear",
    ("Pure Logistic", K + "logistic_dataset", 174),
    ("TF-IDF Centered Tuned", K + "dataset", 208, "K-Means"),
    ("Linear120k", K + "pool120k_dataset", 259, "K-Means"),
    ("Linear V2 200k", "linear_v2/weights", 292, "SimKNN"),
)
family(
    "MLP",
    ("Punctuation Only", A + "punctuation_mlp/punctuation_only.joblib", 100),
    ("Char MLP", A + "mlp/model.joblib", 151),
    ("Char + Punctuation MLP", A + "punctuation_mlp/text_plus_punctuation.joblib", 168),
    ("MLP 256 Cosine 120k E3", K + "mlp_cosine_dataset", 277),
)
family(
    "SVM",
    ("Char SVM", A + "linear/char_svm.joblib", 171),
    ("Word + Char SVM", A + "linear/word_char_svm.joblib", 172),
    (
        "Cluster Centered SVM",
        A + "cluster_centered",
        197,
        "svm_classifier.joblib 和 preprocessing.joblib",
    ),
)
family(
    "DeBERTa",
    ("DeBERTa Mixed E1", A + "deberta_mixed/epoch_1", 104),
    (
        "DeBERTa Pool 81k",
        K + "deberta_pool81k_dataset",
        259,
        "该训练轮次的最佳记录，导出步数未标明",
    ),
    ("DeBERTa Pool 120k", K + "deberta_pool120k_dataset", 275),
    (
        "DebMark 200k Plus2 S1-12500",
        C + "debmark-200k-plus2",
        296,
        "私有云端权重，记录见 deberta_marked/compare_modern.py",
    ),
)
family(
    "ModernBERT",
    ("ModernBERT Large S1 E1.5", B + "stage1/best", 315),
    ("ModernBERT Large S2 E6", K + "modernbert_large_s2e6_dataset", 323),
)
family(
    "Qwen Mean",
    ("Qwen3-8B Carrot S4500", M + "kaggle-4500/adapter", 275),
    ("Qwen3-8B Carrot S6750", M + "kaggle-6750/adapter", 290),
    (
        "Qwen3-8B Carrot S9250",
        K + "carrot_mean_s9250_dataset",
        310,
        "训练记录 loss 1.1621，统一重测 303/540",
    ),
    (
        "Qwen3-8B S9250 ROCm E3",
        K + "qwen3_s9250_rocm_e3_dataset",
        310,
        "统一重测 310/540，log loss 1.0443",
    ),
)
family(
    "Llama Mean",
    (
        "Llama-3.1-8B Final S8000",
        A + "qlora_open_pool/llama31_carrot_v20_l4/result/final_adapter_8000",
        301,
    ),
    ("Llama-3.1-8B S6500", K + "llama31_mean_s6500_dataset", 305, "验证 loss 1.1984"),
    ("Llama-3.1-8B S6750", K + "llama31_mean_s6750_dataset", 305, "验证 loss 1.1599"),
)
family(
    "Gemma Mean",
    ("Gemma4-12B ROCm Pool", G + "rocm/result/pool/adapter", 188),
    ("Gemma4-12B ROCm Official", G + "rocm/result/official/adapter", 240),
    ("Gemma4-12B S8000", G + "qlora/s8000_adapter", 305, "可能与外部训练数据重叠"),
    (
        "Gemma4-12B Hold540 E3",
        G + "qlora/hold540/adapter_e3",
        329,
        "可能与外部训练数据重叠",
    ),
)
family(
    "Depth",
    ("Qwen3-8B Depth S1-6250", A + "qwen8b_depth/best_s1", 314),
    (
        "Llama-3.1-8B Depth S1-6250",
        A + "llama8b_depth/done.json",
        321,
        "仅训练记录，未找到本地 S1 权重",
    ),
    ("Llama-3.1-8B Depth S2-270", A + "llama8b_depth/kaggle_s2", 336),
    ("Qwen3-8B Depth S2-135", K + "qwen8b_depth_s2_dataset", 346),
)
family(
    "WeMM Embed",
    ("WeMM-9B INT8 S1-6250", A + "wemm9/best_s1", 321),
    ("WeMM-9B INT8 S2-135", A + "wemm9/kaggle_s2", 340),
)
family(
    "Gemini ClassLM",
    ("Gemini Sibling E1", A + "gemini_sibling/out/epoch_1", 45, "三分类原始成绩"),
    ("Gemini Sibling E2", A + "gemini_sibling/out/epoch_2", 49, "三分类原始成绩"),
    n=90,
)
family(
    "GLM Linear",
    ("GLM Style", H + "style.joblib", 31),
    ("GLM TF-IDF + Style", H + "tfidf_style.joblib", 36),
    ("GLM TF-IDF", H + "tfidf.joblib", 37),
    n=60,
)
ranked = len(entries)
add(
    "Gemma Mean Full",
    "Gemma4-12B FinalE2",
    K + "gemma4_12b_finale2_dataset",
    note="全量训练，和 Hold540 E3 分开",
)
add(
    "Qwen Fold",
    "Qwen3-8B Five Fold",
    C + "qwen3-8b-adapters",
    note="五折 OOF 36.31%，私有数据集",
)
add("Gemini Pair", "Gemini Flash Single", A + "gemini_sibling/single", note="成对专家")
add("GLM Gate", "GLM Cascade Head", A + "glm_cascade/glm_head.npz", note="GLM 专家")
add(
    "GLM Two Stage",
    "External + Official",
    A + "glm_two_stage/external_plus_official_selected.pt",
    note="两阶段二分类",
)
add(
    "GLM Official",
    "Official Only",
    A + "glm_two_stage/official_only_selected.pt",
    note="官方二分类",
)
add(
    "Claude GLM MLP",
    "Claude GLM Neural MLP",
    A + "glm_cascade/claudeglm_neural/mlp_head.pt",
    note="家族纠错",
)
add(
    "Claude GLM DeBERTa",
    "Claude GLM Neural Delta",
    A + "glm_cascade/claudeglm_neural/deberta_binary_delta.pt",
    note="家族纠错",
)
for key in ["style", "tfidf", "tfidf_style"]:
    add(
        "GLM Aux " + key.replace("_", " ").upper(),
        key + "_claude",
        H + key + "_claude.joblib",
        note="Claude 辅助头",
    )
for name, src in [
    ("Qwen Embed", "qwen8b_embed_depth"),
    ("Gemma Depth", "gemma4_12b_depth"),
    ("DebMark Large", "debmark_large_dsw"),
    ("DebMark 4H", "debmark_4h"),
    ("DebMark T4", "debmark_colab_t4"),
    ("Nanbeige ATLAS", "nanbeige_atlas"),
]:
    add(name, src, src, note="实验代码，未分级")


def build():
    assert len(set(e["id"] for e in entries)) == len(entries)
    lines = [
        "# 自制模型名录",
        "",
        "同路线由低到高使用原名、Plus、Pro、Max。等级在本路线内有效，缺档保留。主要按本地验证准确率排名，同分先查统一重测，再看较低的验证损失。模型以可区分的训练版本为单位，常规中间步、公共模型和融合 Notebook 不单独定级。",
        "",
        "18 分类采用各版本记录的 540 条开发集成绩。Linear 按默认推理方式，其他主模型按单模成绩。不同训练批次可能存在数据重叠，不能视为独立测试。专用分类器按自己的验证集单列。",
        "",
        '本地入口为相对软链接。原目录、Kaggle 标识和提交历史保留。在项目根目录运行 `python3 models/catalog.py --build` 可重建入口。使用 `python3 models/catalog.py "Depth Max"` 查询原位置。',
        "",
    ]
    for i, e in enumerate(entries):
        if i in [0, sum(x["total"] == 540 for x in entries), ranked]:
            lines += [
                "## "
                + (
                    "18 类模型"
                    if i == 0
                    else "其他版本和实验" if i == ranked else "专项模型"
                ),
                "",
                "| 新名称 | 原模型 | 验证准确率 | 备注 |",
                "|---|---|---:|---|",
            ]
        p = e["path"]
        dest = p
        if not p.startswith("https://"):
            target = ROOT / p
            if not target.exists():
                raise FileNotFoundError(target)
            dest = e["id"]
            link = D / dest
            if not link.is_symlink():
                link.symlink_to(
                    os.path.relpath(target, D), target_is_directory=target.is_dir()
                )
            assert link.resolve() == target.resolve()
        score = (
            f"{e['correct']/e['total']:.2%} ({e['correct']}/{e['total']})"
            if e["total"]
            else "—"
        )
        lines.append(f"| [{e['name']}]({dest}) | {e['old']} | {score} | {e['note']} |")
        if i + 1 in [ranked, sum(x["total"] == 540 for x in entries)]:
            lines.append("")
    (D / "README.md").write_text("\n".join(lines) + "\n")
    (D / "catalog.json").write_text(
        json.dumps(entries, ensure_ascii=False, indent=2) + "\n"
    )
    print(len(entries), "entries,", ranked, "ranked")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("name", nargs="?")
    parser.add_argument("--build", action="store_true")
    args = parser.parse_args()
    if args.build:
        build()
    elif args.name:
        found = [
            e
            for e in entries
            if args.name.casefold() in [e[k].casefold() for k in ["name", "old", "id"]]
        ]
        if len(found) != 1:
            parser.error("No unique match")
        print(found[0]["path"])
    else:
        print("\n".join(e["name"] + " ← " + e["old"] for e in entries))
