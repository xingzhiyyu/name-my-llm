# Meta-Llama-3.1-8B 六层读出实验

复刻 `qwen8b_depth` 两阶段 BF16 LoRA + 六层深度读出方案到 `unsloth/Meta-Llama-3.1-8B`（32 层，hidden_size=4096）。

数据复用 `artifacts/modernbert_large/build_clean_200k.py` 的 v20 结果（200,000 条 Open Pool + 2,159 条官方训练 + 540 条官方验证），训练入口逐文件校验 SHA-256 与题目隔离。

- LoRA: rank 16, alpha 32, dropout 0.05，注入 `q/k/v/o/up/gate/down_proj`
- 六层读出位置: 第 `5, 11, 16, 21, 27, 32` 层独立 LayerNorm + 可学习权重 + 掩码注意力门 + L2 归一化余弦分类头（初始温度 0.05）
- 截断: 最多 1,024 token（首 768 + 尾 256），右侧 `eos_token_id` 补齐
- Stage 1: 1 epoch, eff_bs=32 (6,250 steps), LoRA lr=1e-4, head lr=8e-4，每 1,250 步验证
- Stage 2: 3 epochs, eff_bs=16 (405 steps), LoRA lr=1e-5, head lr=8e-5，每轮验证
- 云端备份: 训练结果（`best_s1`/`best_s2`、`resume.pt`、验证 logits 与日志）通过 `send_cloud.py` / `cloud_save.py` 由 Colab 直传魔搭私有仓库 `omoom0/ntl-llama8b-depth-200k-1214`，不下载大权重至本地。
