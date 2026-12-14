# Gemma 4 12B 两阶段风格分类训练

本包用于 18 类 Name That LLM 实验，复用 Qwen3-8B depth 方案的数据和训练超参数。使用 Google/gemma-4-12B 原始底模的文本主干，从新建的 LoRA 开始训练。包内含 3 份 Parquet 数据、清洗报告、代码、Colab 示例和校验文件。底模、Python 依赖和训练结果均需另行下载或生成。

## 启动

推荐 Linux、Python 3.11 或 3.12、pip 23+、预装与显卡匹配的 PyTorch 2.9+，单张 BF16 A100 40 GB 或更大 GPU，主机内存建议 48 GB 以上，空闲磁盘建议 40 GB 以上。需要 bash、curl、sha256sum、venv。显存需求随驱动和实现变化，实际 12B 显存占用尚未实测。

在压缩包所在目录执行以下命令。

```bash
unzip gemma4_12b_depth.zip
cd gemma4_12b_depth
bash run.sh
```

首次运行会校验文件、创建继承系统 PyTorch 的 .env-gemma 环境、安装依赖、测试微型模型，并从 ModelScope 下载约 23.92 GB 的底模至 model/。下载可续传。请遵守模型和数据的使用条款。已有完整底模时指定目录即可，目录中应有 config.json、tokenizer 文件、权重或其分片和索引。使用原始 12B 版本。

```bash
MODEL_DIR=/workspace/gemma-4-12B OUT_DIR=/workspace/runs/gemma_depth bash run.sh
```

- `bash run.sh --check` 只校验文件，无需网络或 GPU。
- `bash run.sh --test` 检查依赖、微型模型前后向、回载和数据隔离，无需下载底模。
- `bash run.sh --checkpointing --tokens 1024` 降低显存用量。默认按显存决定是否开启梯度检查点。tokens 控制微批次的填充后 token 预算，不改变有效批量。
- `PYTHON=/path/to/python bash run.sh` 指定已安装 GPU PyTorch 的解释器。若依赖已齐全，可设置 SKIP_INSTALL=1。
- Colab 用户可上传包内的 Colab.ipynb 打开，选择 GPU，再将原 ZIP 上传至 /content。示例将训练结果存入个人 Drive，预留至少 5 GB。下载的模型位于临时机器上。不要在多个会话对同一输出目录并发训练。

## 方法

- 用 Open Pool v20 从 348,023 条中筛出的 200,000 条跑 Stage 1。按官方固定划分，Stage 2 仅训练 2,159 条，另 540 条用于验证。数据文件和清洗报告位于 data/。训练时检查哈希、文本精确重复、官方文本重合、题目分组隔离和类别。仅使用文本作为模型输入。
- BF16 冻结底座，LoRA rank 16、alpha 32、dropout 0.05。取约六等分位置的六层，按 Gemma 实际层数计算。独立 LayerNorm、可学习层权重、掩码注意力池化、L2 归一化余弦分类头与可学习温度。最多 1,024 token，超长保留首 768 和尾 256。种子 42。
- Stage 1 一轮，有效批量 32，6,250 步。LoRA 和分类头峰值学习率分别为 1e-4 和 8e-4，每 1,250 步验证。Stage 2 从 Stage 1 最后一步接续，重建优化器，训练三轮，有效批量 16，每轮 135 步，峰值学习率 1e-5 和 8e-5。每轮验证，按均衡准确率最高、同分交叉熵较低选择各阶段最佳。
- 可用 `OUT_DIR=mean_run bash run.sh --mode mean` 独立运行均值池化线性头对照。不要共用不同实验的输出目录。

## 续训与导出

默认输出 gemma_depth_run/。第 50、150 步及每 250 步、每轮末保存 resume.pt，另保留 first50.pt。中断后使用相同输出目录和命令重跑，自动从最近断点恢复。换机器请复制整个输出目录，并确保底模一致。仅加载可信断点。已完成的目录会拒绝重新训练。

- train.log、metrics.jsonl 和各 s1_*.npz、s2_*.npz 包含训练记录和验证 logits，数组字段为 ids、classes、y、logits。
- best_s1/ 和 best_s2/ 含 LoRA 适配器、head.pt、settings.json 和 metrics.json。推理必须一起使用适配器和自定义分类头，按 settings.json 中 labels 的顺序解读结果。
- done.json 标记训练结束。用 `.env-gemma/bin/python verify_checkpoint.py gemma_depth_run/resume.pt` 检查默认 depth 断点。
- 修改源码后应重新生成 SHA256SUMS 再启动。原项目的 Qwen 验证分数不代表 Gemma 训练结果。
