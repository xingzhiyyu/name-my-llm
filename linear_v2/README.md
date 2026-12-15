# Linear V2 · 18 类文本来源分类

## 直接推理

在项目根目录运行以下命令。输入为含有 `text` 列的 CSV 或 Parquet，可附带 `id`。输出是预测类别和按类别命名的 18 列原始分数。

```sh
.venv/bin/python linear_v2/infer.py input.csv predictions.csv
```

推理需要 Python、NumPy、SciPy、pandas 和 scikit-learn。读取 Parquet 还需要 pyarrow。运行时只加载 `weights/views.npz` 和 `weights/linear_v2.npz`。前者保存四个词表与 IDF，后者保存 18 类标签、线性系数和偏置。导出的权重不依赖 pickle 或 GPU。

默认在整批待测文本上计算 SimKNN，批次组成会影响预测。单条、少于 20 条、没有相似邻居的文本都保留原始分数。使用 `--raw` 关闭去偏。需要融合时，先核对标签顺序并单独校准分数尺度。

## 训练方法

| 通道 | 特征数 | n-gram | 乘数 |
| --- | ---: | --- | ---: |
| 区分大小写的字符 | 100,000 | 2–5 | 1.00 |
| 词和独立标点 | 47,981 | 1–2 | 0.82 |
| 大小写模式、长度分箱、数字和标点 | 12,806 | 2–4 | 0.48 |
| 功能词、标点和内容词占位符 | 20,000 | 1–4 | 0.58 |

四路各自进行对数词频缩放和 L2 归一化。只在 2,159 条官方训练文本上学习词表与 IDF，另外使用 200,000 条清洗过的外部样本。训练代码只读取文本和标签。官方验证集固定为 540 条，不参与拟合或选择最终权重。

每步使用一批 1,000 条外部样本及完整官方训练集。外部样本按类别频次倒数加权。外部与官方交叉熵占比分别为 75% 与 25%，另加 L2 正则。Adam 共训练 200 步，最后 50 步衰减学习率。保存 60、120、200 步的诊断结果，默认模型为完整一轮的第 200 步。

官方训练和推理分别从各自文本构图，用词及词边界字符 TF-IDF 计算余弦相似度。选择相似度至少 0.175 的前 20 个邻居，以有效邻居数控制去偏强度，包含自身进行加权居中，最后加上分类偏置。外部训练批次不做组内居中。

## 复现

在带 CUDA 的训练目录放入本目录的 Python 文件和以下输入，训练还需要 PyTorch 和 joblib。

- `artifacts/modernbert_large/` 下的 `official_train_2159.parquet`、`official_val_540.parquet`、`open_pool_clean_200k.parquet`。外部数据源为 Carrot Production 的 Name That LLM Open Pool，经项目清洗脚本筛选。
- 仅复现旧版对照时需要 `kaggle_submission/pool120k_dataset/` 下的 `vocab.json`、`portable_model.npz`。

```sh
python cache.py
python train.py
python verify.py official_val_540.parquet eval.npz --weights .
```

训练目录中的 `linear_v2.npz` 与 `views.npz` 配套使用。验证用的 logits、标签和样本 ID 存在项目的 `artifacts/linear_v2/eval.npz`。每次重训请使用单独目录，避免混用历史缓存。

## 固定验证集结果

| 推理方式 | Linear120k | Linear V2 |
|---|---:|---:|
| 原始分类 | 205/540 · 37.96% | 246/540 · 45.56% |
| 相同 SimKNN，保留偏置 | 262/540 · 48.52% | 292/540 · 54.07% |
| 各自默认方式 | 259/540 · 47.96% | 292/540 · 54.07% |

旧版默认是 K-Means。使用各自默认方式时，新版改对 95 条、改错 62 条，净增加 33 条。宏平均 F1 从 0.4604 提升至 0.5234。配置与模型同时变化，不能把全部增益归因于某个特征或更多外部数据。上述结果来自本地固定验证集，没有线上测分。

导出后在另一套 scikit-learn 环境重新推理 540 条文本，原始分类与去偏分类均与远端逐条一致。最大绝对分数误差为 1.20e-6 以内。详细记录见 metrics.json。
