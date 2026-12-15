# Qwen3-Embedding-8B Native 八层 Last-Token 读出实验 (INT8 LoRA, 复刻 0.679 配方)

按 `concyclics 0.679`（`ntl-native-q8-multidepth-fivefold-0679`）的 Native Embedding 配方，在 `Qwen/Qwen3-Embedding-8B` 上以 8-bit (`int8_ao`, TorchAO `Int8WeightOnlyConfig` + BF16 计算) 底座训练两阶段 LoRA，数据使用我们零泄漏的 v20 clean 200k + 官方 2,159 训练 / 540 验证切分。

- **输入与原生模板**：`Instruct: Identify the language model that generated the text based on its writing style.\nQuery: {text}` + 末尾 `<|endoftext|>` (151643)，`max_length=512`，右侧补齐。
- **底座与 LoRA**：`Qwen/Qwen3-Embedding-8B` 冻结 INT8 底座 + rank 16, alpha 32, dropout 0.05 注入 `q/k/v/o/gate/up/down_proj`（252 对）。
- **八层 Last-Token 读出**：第 `[3, 6, 9, 12, 18, 24, 30, 36]` 层取最后一个有效 token（`<|endoftext|>`）；第 36 层做原生 L2 归一化；8 层各自独立 `LayerNorm(4096)` 后拼接为 **32,768 维**，经 `Dropout(0.1)` 送入双线性头 `plain(32768→18)` 与 `centered(32768→18)`。
- **Stage 1（v20 200k Open Pool）**：2 epochs, eff_bs=64 (6,250 steps), adapter_lr=2e-4, head_lr=5e-4, warmup 10%, cosine decay, label_smoothing=0.05, class_weight_cap=5.0；每 0.5 epoch (1,562 步) 评估。
- **Stage 2（官方 2,159，按 `prompt_id` 分组）**：拷贝 `plain → centered`，2 epochs, 4 prompt groups/step, adapter_lr=5e-5, head_lr=5e-4, `ce_centered` 损失 `L_plain + 0.5 * L_centered`（组内均值居中 + `centered.bias`），每轮评估 `plain` / `centered` / `blend50`。
- **云端备份**：训练结果由 Colab 直传魔搭私有仓库 `omoom0/ntl-qwen8b-embed-depth-200k-1214`，不下载大权重至本地。
