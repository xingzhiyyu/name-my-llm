# Gemini Flash 单篇判别器

解压后进入目录，安装 numpy、scipy、pandas 和 scikit-learn，运行以下命令。只需 CPU，无需联网或加载大模型。

```sh
python single_text.py --text "Paste one English answer here."
```

输出表示已知这段回答来自 Gemini 3.6、3.7 或 3.8 Flash 之一时，三个候选版本各自的估计概率。它不能单独判断文本是否来自 Gemini。模型针对英文回答训练。

在 18 类分类器中可用以下接口复核。输入须为逐行归一化的概率矩阵，列序与 classes 一致。

```python
from single_text import Detector
detector = Detector(".")
scores = detector.predict(answer)
revised = detector.rerank(texts, probs, classes)
```

只有原预测前两名都属于三个 Flash 版本才复核。固定每行 Flash 概率总和，按各版本候选概率平方根乘入并重新归一化。不使用题号、其他回答或批次分布。

## 训练与验证

项目根目录运行以下命令可复现。第二条训练命令可放在远端，传入包含 pool.parquet 和 eval.parquet 的目录，训练后把两套词表、权重和 margins.npz 放回 single 目录。评估脚本另需项目已有的 ClassLM、GLM 特征与两个底座模型的缓存。

```sh
python -m gemini_sibling.eval_single --prepare
python -m gemini_sibling.single_text --dir artifacts/gemini_sibling/single
python -m gemini_sibling.eval_single
python -m unittest gemini_sibling.test_single
```

词和字符两种 TF-IDF 各训练三个线性 SVM。每对版本仅使用两边各至少 40 条的来源，同一来源两边的总权重相等。用 360 条官方训练回答做逻辑回归校准，按题目隔离的五折选正则强度。题号不作为特征。验证集按题目与训练集隔离，已经用于多轮探索。

results.json 中 text 是随包提供的模型，ref 为两种 GLM 参考模型的逐篇统计。classlm 为已有 Qwen3-4B ClassLM 的特征。conditional90 只考察已知是三个 Flash 版本的回答。selected 依据训练折对数损失为每对版本选特征，依赖另两个模型的缓存，未在全部 540 条上验证。full540.text_flash 才是包内 rerank 对 Qwen8B-Depth 和 ModernBERT 两个原始输出逐篇等权融合的复核结果。没有在隐藏测试集上评估。
