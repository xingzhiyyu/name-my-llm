# Qwen3-8B S9250 续训（单卡 ROCm）

解压后，在 Linux ROCm PyTorch 镜像中执行以下命令。建议 Python 3.10–3.12、PyTorch 2.6+、支持 BF16 的 AMD GPU，优先使用 32 GB 以上显存，至少预留 25 GB 磁盘和 32 GB 主机内存。需有 curl、sha256sum 和 pip。

```bash
cd qwen9250_rocm
bash run.sh
```

首次执行校验文件，直接使用镜像的 ROCm Python，将依赖装入当前目录 .deps-rocm，不重新解析或安装 torch，从魔搭下载 Qwen/Qwen3-8B（约 16 GB）。若下载中断，重新执行即可尝试续传。已有底模可指定绝对路径。

```bash
MODEL_DIR=/workspace/Qwen3-8B bash run.sh
```

默认优先使用 /opt/venv/bin/python，否则使用 python3。可用 PYTHON 指定 ROCm Python 解释器。仅核验文件可以运行 bash run.sh --check。显存不足可尝试以下命令。

```bash
bash run.sh --batch 1 --checkpointing
```

## 训练与结果

- 从 best-9250 的 LoRA 和 18 类 score 权重开始，重新建立 AdamW 优化器和学习率调度。冻结 BF16 底模，更新 FP32 LoRA 和分类头。原训练使用量化底模，因此第 0 轮分数可能与原记录不同。
- 训练使用固定的 2159 条，另外 540 条仅做验证。按 prompt_id 分离。保留原始 masked mean、首 768 加尾 256 token、右侧 padding 和字母序类别。该验证集曾用于挑选模型。
- 默认 3 轮，有效批量 16，每轮 135 步。峰值学习率 1e-5，预热 5% 后余弦衰减。可用 bash run.sh --epochs 5 --lr 5e-6 调整。每次启动从 S9250 开始并创建新目录。
- runs/时间戳/ 下的 epoch_0 为原始基线，epoch_1 至 epoch_3 为各轮 adapter、类别、池化配置、验证指标及 val_logits.npz。数组键为 ids、classes、logits。best.txt 给出验证集均衡准确率最高的目录名，同分按交叉熵更低者选，允许第 0 轮胜出。last.txt 为最后完成的轮次。metrics.jsonl 保存各轮记录。logs/ 存放训练日志。
- 下载成果时保留整个最佳目录。推理须使用同样的均值池化分类器。包内无底模、GPU 驱动或 ROCm PyTorch。
