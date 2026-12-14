# Qwen3-8B 六层读出实验

数据复用 `artifacts/modernbert_large/build_clean_200k.py` 的 v20 结果。348,023 行原始池经风险标记、相似度、长度、去重、来源质量、同题同模型上限、分组质量排序等筛选后保留 200,000 条。类别有上限，数量仍有差异。训练入口逐文件校验 SHA-256，检查精确重复、官方训练和验证的题目隔离。模型只接收文本。

在已有的 Colab CLI 会话 ntl-q8-a100 中首次部署时，从仓库根目录运行以下命令。

```bash
bash qwen8b_depth/prepare.sh
bash qwen8b_depth/transfer.sh qwen8b_depth/{data,train,model,test_model}.py root@ntl-q8-a100:/content/
```

在仓库根目录执行以下命令。当前 A100 的训练通过内核前台运行，进程锁防止重复启动。transfer.sh 检查本次 GPU 实例标识，更换实例后需同步调整。恢复时先把本地备份的 resume.pt 放回 /content/depth_run/，并保留之前的评估结果及 best_s1、best_s2（如有）。

```bash
colab exec -s ntl-q8-a100 --timeout 0 -f qwen8b_depth/launch_colab.py
```

从 BF16 原模型注入 rank 16 LoRA，保留前 768 和尾 256 token。第 6、12、18、24、30、36 层逐 token 独立 LayerNorm，学习六个混合权重。线性注意力门从均匀权重开始，忽略 padding。余弦分类头对向量及类别权重做 L2 归一化，初始温度 0.05。

Stage 1 有效批量 32，跑一轮，使用最终步权重进入 Stage 2，重置优化器。Stage 2 有效批量 16，官方训练 2,159 条跑三轮。两阶段分别以 540 条验证集上的均衡准确率选最佳，同分取交叉熵较低的检查点。该集合已反复用于选模。第 50、150 步、每 250 步及每轮末保存断点，第 50 步另存 first50.pt。验证 logits 的顺序与官方验证 parquet 一致。

推理用 `Classifier(backbone('qwen'), 'depth', Path('depth_run/best_s2')).cuda().eval()`，配合相同分词、截断、右侧补齐与 BF16 autocast。必须同时保存 PEFT 适配器、head.pt 和 settings.json。

同数据对照可另跑 `python -u train.py --mode mean --out mean_run --tokens 1536`。旧的 S9250 训练数据量、训练方式不同，仅作参考。
