# Gemma 4 12B · NVIDIA A10 24 GB 训练包

用 Gemma 4 12B 文本主干做 18 类来源分类。适配 A10 的核心是 NF4 双重量化、BF16 运算和梯度检查点。保留 Qwen 实验的训练样本、分层读出和两阶段学习率。没有在 A10 实卡上测过完整 12B，请先试跑。

## 快速启动

推荐单张 NVIDIA A10 24 GB、Linux x86_64、Python 3.11 或 3.12、pip 23+、与驱动匹配的 CUDA PyTorch 2.9+、32 GB 以上主机内存、40 GB 以上空闲磁盘。需要 bash、curl、sha256sum、venv 和网络。使用原始 Google/gemma-4-12B，遵守模型和数据的使用条款。首次安装继承主环境的 PyTorch，底模约 23.92 GB，从 ModelScope 下载到 model/，支持断点续传。4-bit 转换在加载时进行。

```bash
unzip gemma4_12b_a10.zip
cd gemma4_12b_a10
bash run.sh --benchmark
```

先用单条 1,024 token 做一次反向传播压力测试，不更新权重，再使用真实数据执行 20 个优化步。gemma_a10_run/benchmark.json 给出第 3 至 20 步的平均秒数、显存峰值（PyTorch 分配的 GiB）及 Stage 1 粗估小时数，不含下载、验证、保存和 Stage 2。样本长度会影响估算。若成功，执行下面的命令从第 21 步继续。也可跳过试跑直接训练。

```bash
bash run.sh
```

- 现有模型可用 `MODEL_DIR=/workspace/gemma-4-12B bash run.sh`，需有完整配置、分词器与权重。也可指定 PYTHON、OUT_DIR，试跑与续训保持相同设置，输出目录放在持久化磁盘。
- 默认微批量最多 4 条、填充后总预算 1,024 token。若显存不足，先检查其他显卡进程，再运行 `bash run.sh --microbatch 1`。长文本仍保留最多 1,024 token，累计到原有效批量。降低微批量会改变随机数消耗。若单条长文本仍溢出，需更多可用显存。
- `bash run.sh --check` 仅校验压缩包内容。 `bash run.sh --test` 安装依赖并验证数据和微型 Gemma，包括 NF4、两阶段恢复和回载，无需 12B 权重。已有匹配依赖可设置 SKIP_INSTALL=1。Colab.ipynb 提供可选的 Colab 启动示例。
- 原 BF16 包的断点不能直接用于此版本。不要同时运行多份训练写入同一目录。

## 实验配置

- Open Pool v20 的 348,023 条清洗至 200,000 条。核验哈希、去重、官方文本重合及分组隔离。官方固定训练 2,159 条，验证 540 条，模型输入仅取文本。
- 冻结 NF4 主干，双重量化，BF16 计算。训练 LoRA 和分类头，AdamW 只维护可训练参数的状态。LoRA rank 16、alpha 32、dropout 0.05。选择六个深度逐层 LayerNorm、学习层权重，掩码注意力池化，余弦分类头与可学习温度。右侧填充，超长保留头 768 尾 256。种子 42。
- Stage 1 一轮 6,250 步，有效批量 32，LoRA 与分类头峰值学习率分别为 1e-4 和 8e-4，每 1,250 步验证。Stage 2 接 Stage 1 最后一步，重建优化器，三轮各 135 步，有效批量 16，学习率 1e-5 和 8e-5，每轮验证。按均衡准确率选最佳，同分取较低交叉熵。
- 单独对照可运行 `OUT_DIR=mean_run bash run.sh --mode mean`。原 Qwen 的分数不能用作本模型的实测成绩。

## 续训与成果

第 20、50、150 步、每 250 步和每轮末保存 resume.pt，另保留 first50.pt。重跑相同命令（去掉 --benchmark）自动恢复。换机器应复制整个输出目录并使用相同底模。仅加载可信断点。已完成的目录不会重复训练。

- train.log、metrics.jsonl、s1_*.npz、s2_*.npz 记录进度、验证指标和 logits，含 ids、classes、y。done.json 为完成标记。
- best_s1/ 和 best_s2/ 各含 LoRA、head.pt、settings.json 和 metrics.json。推理使用同一 NF4 底座和自定义分类头，标签顺序以 settings.json 为准。
- 训练环境中执行 `.env-gemma/bin/python verify_checkpoint.py gemma_a10_run/resume.pt` 可核验断点。

```python
from pathlib import Path
import torch
from model import build_model
m = build_model("model", mode="depth", adapter=Path("gemma_a10_run/best_s2"))
# input_ids 与 attention_mask 应按训练时相同的分词和截断规则准备
with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
    logits = m(input_ids.cuda(), attention_mask.cuda()).float()
```
