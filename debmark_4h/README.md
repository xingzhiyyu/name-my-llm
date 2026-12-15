# 魔搭 4 小时版 · DebMark Large 双头

选用预装 CUDA PyTorch 2.4+ 的 Linux 单卡环境，建议 Python 3.11、A10 24 GiB 或更大，主机内存 16 GiB 以上，预留磁盘 25 GiB。没有实际测量整轮 GPU 时间或显存。上传到私有工作区。无需登录 Hugging Face。

    cd /mnt/workspace
    unzip -q debmark_4h.zip
    cd debmark_4h
    nohup bash run.sh > train.log 2>&1 < /dev/null &
    tail -f train.log

默认从本次命令启动时起计 210 分钟，包含依赖、权重下载、分组、分词、训练、验证和保存。脚本不知道实例还剩多久，开机、上传、解压、另一次测速和上一次执行的时间不会自动扣除。建议把平台剩余分钟数减去 15–30 分钟设为 MINUTES。比如只剩 180 分钟时用以下命令代替上面的 nohup 行。

    MINUTES=160 nohup bash run.sh > train.log 2>&1 < /dev/null &

不要先跑 benchmark，正式训练直接打印速度和峰值显存。脚本不会关闭机器或自动提交比赛。重复启动会检查进程锁。中途退出后按剩余时长设置 MINUTES，运行同一命令恢复。在原目录续训时不要解压覆盖。

## 时间安排

- 优先保留官方微调时间。模型先在 200k 清洗样本上按随机打乱的文本小组训练，最多一轮。每 20 步估算吞吐，训练 40 步后打印预期步数。一般为第二阶段预留至少 30 分钟，速度偏慢时提高预留，上限为第一阶段开始时剩余时长的 55%。另有约 5 分钟或更多的验证和保存缓冲。预处理也会耗时。
- 到切换点立即验证第一阶段。run/stage1_complete.json 中的 rows_seen 是实际经过的行数，early 表示是否提前切换。第二阶段从最佳阶段一权重开始，官方 2159 条计划训练三轮，每轮约 130 步，540 条验证。时间紧时提前验证并存断点，不保证每轮都跑完。
- 每 15 分钟左右和阶段一第 50 步尝试保存断点，第二阶段每个未结束的轮次也保存。进入第二阶段后续训会优先恢复第二阶段，否则从已选的一阶段模型重新进入第二阶段。到时进程会被外层计时器停止，若安装、下载、预处理或个别读写阻塞，可能来不及保存新结果。以来得及写完的文件为准。实例重置前请自行下载保存。
- run/done.json 表示计划的官方阶段已结束。run/best_s1.safetensors 和 run/best_s2.safetensors 是各阶段完整最佳模型。至少保留最佳模型、run/settings.json、best_s*.json、metrics.jsonl 和验证 NPZ。恢复训练还需 resume.pt、stage1_complete.json（若已生成）和原包。若想独立重练，请使用 --out run_new。
- 轻量版内置数据和分词器，从 https://modelscope.cn/models/microsoft/deberta-v3-large 自动下载约 833 MiB 权重并校验 SHA256；完整版文件名 debmark_4h_full.zip，已含同一权重。首次安装依赖需要联网，装入本地 .deps，不替换系统 PyTorch。依赖已匹配可设置 SKIP_INSTALL=1。

## 模型和复查

DeBERTa-v3-large 全参数微调，最大长度 384。双标记分别表示词法和排版。两套头分别学习最后一层均值向量和减去组内均值的向量，训练损失为普通头 CE 加 0.5 倍成组样本的相对头 CE。推理权重 65% / 35%，单例只走普通头。根据验证集 mixed 的均衡准确率、再按交叉熵选择最佳模型。验证集反复用于选模，仅供对照。

各数据集独立按其文本的稀疏词 TF-IDF 余弦相似度分组，阈值 0.18，每组最多 6 条。训练、验证、预测时都保持整组。prompt_id 仅用于固定划分的隔离检查，不参与模型和分组。预测时一次性传入测试集全体 id、text 两列。

    bash run.sh --predict test.csv --weights run/best_s2.safetensors --output predictions.parquet

显存不足先试 TOKENS=2304 bash run.sh。仍然不足可另起目录 bash run.sh --freeze-words --out run_frozen。默认支持 BF16 的卡用 BF16，其余 CUDA 卡用 FP16 加动态缩放。bash run.sh --test 用微型随机模型验证训练保存流程。bash run.sh --check 校验文件。训练只在私有环境进行，勿公开分发数据。
