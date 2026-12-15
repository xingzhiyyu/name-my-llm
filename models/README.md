# 自制模型名录

同路线由低到高使用原名、Plus、Pro、Max。等级在本路线内有效，缺档保留。主要按本地验证准确率排名，同分先查统一重测，再看较低的验证损失。模型以可区分的训练版本为单位，常规中间步、公共模型和融合 Notebook 不单独定级。

18 分类采用各版本记录的 540 条开发集成绩。Linear 按默认推理方式，其他主模型按单模成绩。不同训练批次可能存在数据重叠，不能视为独立测试。专用分类器按自己的验证集单列。

本地入口为相对软链接。原目录、Kaggle 标识和提交历史保留。在项目根目录运行 `python3 models/catalog.py --build` 可重建入口。使用 `python3 models/catalog.py "Depth Max"` 查询原位置。

## 18 类模型

| 新名称 | 原模型 | 验证准确率 | 备注 |
|---|---|---:|---|
| [Linear](linear) | Pure Logistic | 32.22% (174/540) |  |
| [Linear Plus](linear-plus) | TF-IDF Centered Tuned | 38.52% (208/540) | K-Means |
| [Linear Pro](linear-pro) | Linear120k | 47.96% (259/540) | K-Means |
| [Linear Max](linear-max) | Linear V2 200k | 54.07% (292/540) | SimKNN |
| [MLP](mlp) | Punctuation Only | 18.52% (100/540) |  |
| [MLP Plus](mlp-plus) | Char MLP | 27.96% (151/540) |  |
| [MLP Pro](mlp-pro) | Char + Punctuation MLP | 31.11% (168/540) |  |
| [MLP Max](mlp-max) | MLP 256 Cosine 120k E3 | 51.30% (277/540) |  |
| [SVM](svm) | Char SVM | 31.67% (171/540) |  |
| [SVM Plus](svm-plus) | Word + Char SVM | 31.85% (172/540) |  |
| [SVM Pro](svm-pro) | Cluster Centered SVM | 36.48% (197/540) | svm_classifier.joblib 和 preprocessing.joblib |
| [DeBERTa](deberta) | DeBERTa Mixed E1 | 19.26% (104/540) |  |
| [DeBERTa Plus](deberta-plus) | DeBERTa Pool 81k | 47.96% (259/540) | 该训练轮次的最佳记录，导出步数未标明 |
| [DeBERTa Pro](deberta-pro) | DeBERTa Pool 120k | 50.93% (275/540) |  |
| [DeBERTa Max](https://www.kaggle.com/datasets/xingzhiyu111/name-that-llm-debmark-200k-plus2) | DebMark 200k Plus2 S1-12500 | 54.81% (296/540) | 私有云端权重，记录见 deberta_marked/compare_modern.py |
| [ModernBERT](modernbert) | ModernBERT Large S1 E1.5 | 58.33% (315/540) |  |
| [ModernBERT Plus](modernbert-plus) | ModernBERT Large S2 E6 | 59.81% (323/540) |  |
| [Qwen Mean](qwen-mean) | Qwen3-8B Carrot S4500 | 50.93% (275/540) |  |
| [Qwen Mean Plus](qwen-mean-plus) | Qwen3-8B Carrot S6750 | 53.70% (290/540) |  |
| [Qwen Mean Pro](qwen-mean-pro) | Qwen3-8B Carrot S9250 | 57.41% (310/540) | 训练记录 loss 1.1621，统一重测 303/540 |
| [Qwen Mean Max](qwen-mean-max) | Qwen3-8B S9250 ROCm E3 | 57.41% (310/540) | 统一重测 310/540，log loss 1.0443 |
| [Llama Mean](llama-mean) | Llama-3.1-8B Final S8000 | 55.74% (301/540) |  |
| [Llama Mean Plus](llama-mean-plus) | Llama-3.1-8B S6500 | 56.48% (305/540) | 验证 loss 1.1984 |
| [Llama Mean Pro](llama-mean-pro) | Llama-3.1-8B S6750 | 56.48% (305/540) | 验证 loss 1.1599 |
| [Gemma Mean](gemma-mean) | Gemma4-12B ROCm Pool | 34.81% (188/540) |  |
| [Gemma Mean Plus](gemma-mean-plus) | Gemma4-12B ROCm Official | 44.44% (240/540) |  |
| [Gemma Mean Pro](gemma-mean-pro) | Gemma4-12B S8000 | 56.48% (305/540) | 可能与外部训练数据重叠 |
| [Gemma Mean Max](gemma-mean-max) | Gemma4-12B Hold540 E3 | 60.93% (329/540) | 可能与外部训练数据重叠 |
| [Depth](depth) | Qwen3-8B Depth S1-6250 | 58.15% (314/540) |  |
| [Depth Plus](depth-plus) | Llama-3.1-8B Depth S1-6250 | 59.44% (321/540) | 仅训练记录，未找到本地 S1 权重 |
| [Depth Pro](depth-pro) | Llama-3.1-8B Depth S2-270 | 62.22% (336/540) |  |
| [Depth Max](depth-max) | Qwen3-8B Depth S2-135 | 64.07% (346/540) |  |
| [WeMM Embed](wemm-embed) | WeMM-9B INT8 S1-6250 | 59.44% (321/540) |  |
| [WeMM Embed Plus](wemm-embed-plus) | WeMM-9B INT8 S2-135 | 62.96% (340/540) |  |

## 专项模型

| 新名称 | 原模型 | 验证准确率 | 备注 |
|---|---|---:|---|
| [Gemini ClassLM](gemini-classlm) | Gemini Sibling E1 | 50.00% (45/90) | 三分类原始成绩 |
| [Gemini ClassLM Plus](gemini-classlm-plus) | Gemini Sibling E2 | 54.44% (49/90) | 三分类原始成绩 |
| [GLM Linear](glm-linear) | GLM Style | 51.67% (31/60) |  |
| [GLM Linear Plus](glm-linear-plus) | GLM TF-IDF + Style | 60.00% (36/60) |  |
| [GLM Linear Pro](glm-linear-pro) | GLM TF-IDF | 61.67% (37/60) |  |

## 其他版本和实验

| 新名称 | 原模型 | 验证准确率 | 备注 |
|---|---|---:|---|
| [Gemma Mean Full](gemma-mean-full) | Gemma4-12B FinalE2 | — | 全量训练，和 Hold540 E3 分开 |
| [Qwen Fold](https://www.kaggle.com/datasets/xingzhiyu111/name-that-llm-qwen3-8b-adapters) | Qwen3-8B Five Fold | — | 五折 OOF 36.31%，私有数据集 |
| [Gemini Pair](gemini-pair) | Gemini Flash Single | — | 成对专家 |
| [GLM Gate](glm-gate) | GLM Cascade Head | — | GLM 专家 |
| [GLM Two Stage](glm-two-stage) | External + Official | — | 两阶段二分类 |
| [GLM Official](glm-official) | Official Only | — | 官方二分类 |
| [Claude GLM MLP](claude-glm-mlp) | Claude GLM Neural MLP | — | 家族纠错 |
| [Claude GLM DeBERTa](claude-glm-deberta) | Claude GLM Neural Delta | — | 家族纠错 |
| [GLM Aux STYLE](glm-aux-style) | style_claude | — | Claude 辅助头 |
| [GLM Aux TFIDF](glm-aux-tfidf) | tfidf_claude | — | Claude 辅助头 |
| [GLM Aux TFIDF STYLE](glm-aux-tfidf-style) | tfidf_style_claude | — | Claude 辅助头 |
| [Qwen Embed](qwen-embed) | qwen8b_embed_depth | — | 实验代码，未分级 |
| [Gemma Depth](gemma-depth) | gemma4_12b_depth | — | 实验代码，未分级 |
| [DebMark Large](debmark-large) | debmark_large_dsw | — | 实验代码，未分级 |
| [DebMark 4H](debmark-4h) | debmark_4h | — | 实验代码，未分级 |
| [DebMark T4](debmark-t4) | debmark_colab_t4 | — | 实验代码，未分级 |
| [Nanbeige ATLAS](nanbeige-atlas) | nanbeige_atlas | — | 实验代码，未分级 |
