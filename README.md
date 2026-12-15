# Name That LLM

[自制模型名录](models/README.md) · [新旧名称和权重路径](models/catalog.json)

**Current Score: 0.584**

Kaggle Name That LLM 竞赛项目。任务是根据回答文本预测生成它的模型，共 18 个类别。仓库包含 CPU 基线、批量推断、外部数据迁移实验，以及 DeBERTa、TF-IDF 和 Qwen3 QLoRA 的融合方案。

在按题划分的 540 条本地验证样本上，TF-IDF 基线经过批内中心化和调参达到 **38.52%**，三路融合经过按题交叉拟合和 Kimi 校准达到 **60.93%**。下面记录各方法的评估条件和复现入口。

## 文本基线与批内中心化

竞赛训练集有 2,699 条回答，覆盖 18 个模型。我们留出 30 个共有题目，把这 540 条回答整体留作验证，剩余 2,159 条用于训练。题号只用来切分、配对和诊断，分类与聚类使用回答文本。

字符 TF-IDF + MLP 的验证准确率为 **27.96%**。加入标点、换行和篇幅特征后达到 **31.11%**，词和字符 TF-IDF + 逻辑回归达到 **32.22%**。冻结的 Qwen 和 BGE 向量在相同验证集上的结果均低于加入标点特征的 MLP。

为减弱题材影响，使用 K-Means 对 TF-IDF 向量聚类，再从各样本向量减去对应中心。验证集沿用训练集中心时，逻辑回归准确率为 **29.44%**。训练和无标签验证批次各自拟合中心时，准确率为 **37.96%**。在训练集内部选择聚类与分类参数后达到 **38.52%**（208 / 540）。

独立拟合中心属于传导式批量推断，以上收益对应整批输入。 [基线训练](train_mlp.py) · [文本聚类对照](train_cluster_centered.py) · [训练内调参](tune_full_tfidf.py)

## GLM 家族分类与数据迁移

针对 `glm-5.3` 和 `glm-5.3-flash` 的二分类，项目收集了五批共 920 道题的同题回答，并通过改写指令句式和目标字数做生成协议对照。

在 Open Pool v18 的分组验证上，240 条训练数据对应约 **50%** 准确率，18,729 条对应 **56.5%**。在竞赛训练集的 20 次按题留出实验中，只用竞赛训练折平均达到 **51.8%**，加入 1,040 条自生成回答后为 **46.6%**。

最新 400 道自生成题中，Flash 的同题回答平均比 5.3 **短约 6 词**。竞赛样本里的平均差方向相反，Flash **长约 9 词**，但估计区间较宽。靠长度做同题排序，在自生成批次的折外样本上排对 **69.3%**，换到竞赛样本只剩 **46.3%**。另一轮按题五折的实验把自生成数据校准后再融合，得到 **54.7%**。只用竞赛数据并在内层折选择正则强度的风格模型得到 **55.3%**。

现有批次的题材和指令同时变化，结果无法单独量化生成指令的影响。 [题目与改写记录](data_sources/prompts/) · [成对回答](data_sources/glm/) · [学习曲线](train_glm_family_big.py) · [竞赛留出对照](evaluate_on_official.py) · [漂移实验](run_glm_drift.py)

## 模型融合与 Kaggle 推理

18 分类方案融合线性分类器和在 Open Pool 上训练的 DeBERTa。基础融合的预测置信差较小时，引入 Qwen3 QLoRA 的分数。加入 Qwen 和 Kimi 校准后，30 条 Kimi 样本中的正确预测从 8 条增至 13 条，误报从 18 次降至 6 次。

| 模型 | 本地验证准确率 | 宏 F1 |
| --- | ---: | ---: |
| 调参后的 TF-IDF + 批内中心化 | 38.52% | 38.07% |
| DeBERTa + 线性分类器 | 57.41% | 56.46% |
| 加入 Qwen3 QLoRA，按题交叉拟合融合参数 | 60.56% | 59.37% |
| 再加入 Kimi 校准 | 60.93% | 59.83% |

以上指标来自开发期间重复使用的 540 条本地验证样本。融合参数按题交叉拟合。 [融合验证脚本](validate_three_model_blend.py)

两个 Kaggle 推理版本都使用文本近邻中心化，并用全局 Sinkhorn 调整整批预测的类别分配。局部校准版额外在近邻图的连通分量内运行 Sinkhorn。两个版本使用相同的模型、温度和融合权重。 [全局版](kaggle_submission/simknn_global_sk_s6750_kernel/infer.py) · [局部校准版](kaggle_submission/simknn_cc_sinkhorn_s6750_kernel/infer.py) · [局部校准版提交回执](kaggle_submission/simknn_cc_sinkhorn_s6750_kernel/submission_receipt.txt)

## 复现

从仓库根目录开始。三个训练脚本只用 CPU 和仓库中的 `train.csv`。先跑 MLP 生成固定划分，后两个脚本会复用它。报告和预测写入 `artifacts/`。

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python train_mlp.py
python train_linear.py
python train_cluster_centered.py
```

- **标点和向量实验。** 对照标点实验和冻结向量实验。后者需额外安装向量依赖并下载编码器。 [标点实验](compare_punctuation.py) · [向量实验](compare_embeddings.py) · [向量依赖](requirements-embedding.txt)
- **同题数据生成。** 用下面的 dry run 检查输入。去掉 `--dry-run` 后会调用 API，从本地 `.env` 读取 `GLM_API_KEY`。可以用 `--out` 指定新输出，续跑会跳过已有的题号和模型组合。 [生成脚本](generate_glm_data.py)
- **Open Pool 实验。** 从来源清单获取下载信息与校验值。学习曲线脚本从 `data_sources/open_pool/v18/ntl_open_pool.parquet` 读取数据。大型下载、权重和训练产物留在本地。 [来源清单](data_sources/open_pool/kaggle_v18/download_manifest.json) · [多分类扩充实验](open_pool_experiment/README.md)
- **Kaggle 推理。** 在对应的提交目录查找 `infer.py` 和 `kernel-metadata.json`，按配置挂载竞赛数据与模型产物。需要本地复核融合指标时，先准备 DeBERTa、线性分支和 Qwen 的缓存预测。 [提交目录](kaggle_submission/) · [提交格式样例](sample_submission.parquet)

```sh
python generate_glm_data.py \
  --prompts data_sources/prompts/batches/ntl_prompt_bank_100.csv \
  --limit 3 --dry-run
```

早期逐批记录、完整对照表和参数可用 `git show 9815172:README.md` 查看。
