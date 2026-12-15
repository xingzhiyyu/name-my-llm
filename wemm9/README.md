# WeMM-Embedding-9B 文本分类实验

只加载腾讯 WeMM 的 Qwen3.5 文本主干，使用回答文本预测 18 个类别。原始模型保留在服务器，产物包含低秩适配器、分类头、类别顺序和逐行预测。

## 训练

训练环境使用 Python 3.12、PyTorch 2.12.1 CUDA 13.0、Transformers 5.24.1、fla-core 0.6.1、tokenizers 0.23.3、safetensors、pyarrow 和 numpy。将本目录的 Python 文件和 run.sh 放在远端同一目录，另将仓库 qwen8b_depth/data.py 放到该目录复用原有数据校验。将 artifacts/modernbert_large 中的 clean_200k_report.json 与对应的三份 parquet 放入 data/。base/ 需要腾讯 WeMM-Embedding-9B 的 config.json、tokenizer.json。download.py 从魔搭 tencent-community/WeMM-Embedding-9B 下载 model.safetensors 并校验原版 SHA-256。

在该目录执行 `bash run.sh`。有下载进程时，可以把进程号作为参数传入，待它结束后自动检查和续传。run.lock 防止重复运行，state 记录当前阶段。若训练被中断，重新执行同一命令会加载 run/resume.pt。

- 右侧填充，按原始文本模板追加 <embedding>。超过 1,024 token 时保留开头 768 和结尾 256。
- 冻结 BF16 主干，在主要注意力和 MLP 投影上训练 rank 16、alpha 32 的 LoRA。分类头学习末 token 与掩码均值的混合比例，用余弦相似度打分。
- 第一阶段使用清洗过的 20 万条数据训练一轮，有效批量 32。第二阶段使用官方 2,159 条训练三轮，有效批量 16。验证集按题目隔离，题号不进入模型。540 条验证数据反复用于选模，不能视作独立榜分估计。
- run/best_s1 和 run/best_s2 分阶段按均衡准确率择优，同分取交叉熵较低的检查点。adapter.pt 包含 LoRA 和分类头，需配套 settings.json。

## 量化与提交端检查

INT8 按每 128 个输入通道共享一个缩放因子，逐矩阵解量化后进行 FP16 线性运算，保留小投影和嵌入表。推理走 PyTorch 的 Gated DeltaNet 路径，不依赖 FLA、bitsandbytes 或 BF16 硬件。

- `python quant_check.py` 会在 24 条真实文本上比较原始主干和量化主干的混合特征。
- `python quant_check.py --adapter best_s2` 在相同的 540 条验证数据上比较 BF16 与 INT8 的类别预测和损失，结果写入对应目录的 quant.json 和 int8.npz。
- 仅需 model.py 与 infer.py 即可离线使用 `infer.infer(texts, base, adapter)`，返回按输入顺序排列的 logits 及类别列表。省略适配器时仅返回混合特征用于检查。可在 T4 上用 `python infer.py --base BASE --adapter ADAPTER --parquet DATA --limit 24` 检查实际峰值显存和执行时间。推理环境需包含相同版本的 Transformers。

test_gpu.py 和 test_pipeline.py 只用随机初始化权重验证形状、梯度、保存及恢复流程。它们的准确率无统计意义。
