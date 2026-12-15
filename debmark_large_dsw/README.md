# DebMark Large · 魔搭 DSW 单卡包

将一个 ZIP 上传到魔搭的私有 Notebook 工作区。轻量版已包含数据与分词器，首次训练会从 ModelScope 下载微软原版 873,673,253 字节权重，校验 SHA256，支持断点续传。完整版额外内置同一份权重。两版都不用登录 Hugging Face。首次安装 Python 依赖需要联网。

## 运行

推荐单卡 A10 24 GiB 或更大、主机内存 16 GiB 以上，磁盘预留 25 GiB。使用预装 CUDA PyTorch 2.4+ 的 Linux 镜像，建议 Python 3.11，支持 3.10–3.13。未实测整轮显存。先确认 nvidia-smi 能看到卡。

    cd /mnt/workspace
    unzip -q debmark_large_dsw.zip
    cd debmark_large_dsw
    bash run.sh --benchmark

完整版的文件名是 debmark_large_dsw_full.zip，解压后的目录相同。短测在 512 条外部样本中跑 6 次真实更新，然后验证 540 条。短测只用于排查环境、梯度和显存，独立写入 run_benchmark，不参与选模。日志显示 peakGiB、sec/step。若换配置重测，指定 --out run_benchmark2。

    nohup bash run.sh > train.log 2>&1 < /dev/null &
    tail -f train.log

直接执行 bash run.sh 也能开始正式训练。关闭网页无需中断后台进程，实例停机仍会中断。重复执行命令从 run/resume.pt 恢复，已完成的目录不会重训。若中断发生在首个断点前会从头开始。进程锁防止同目录重复开跑。指定 --out run_new 可重开，换训练轮数或冻结词嵌入需新目录。

- bash run.sh --check 只校验文件。bash run.sh --test 用微型随机模型和少量真实文本检查两阶段流程，CPU 即可。
- bash run.sh --download 只准备权重和依赖。依赖装入本目录 .deps，保留系统 CUDA PyTorch。已有匹配依赖可设 SKIP_INSTALL=1。
- 默认开启梯度检查点。支持 BF16 就使用 BF16，否则 FP16 + 动态缩放。遇到显存不足先用 TOKENS=2304 bash run.sh。仍不足可用 TOKENS=2304 bash run.sh --freeze-words --out run_frozen，冻结词嵌入后训练其他层。
- --epochs 2 可选外部两轮，--official 3 指定官方轮数。全量训练先对各数据集独立做 CPU 分组、打标、分词，GPU 暂时空闲正常。cache 内生成的本地缓存可复用。
- --stop-after 50 在第一阶段第 50 步保存退出，可用同一条命令去掉该参数后继续。另每 250 步、验证点和阶段结束时保存。断点只加载自己生成的文件。

## 方案

微软 DeBERTa-v3-large，24 层、1024 维。保留词法和排版两套标记，各有独立的可训练嵌入，零初始化。按原文偏移映射 SentencePiece。序列最长 384，超长保留正文前 286 和末 96 个 token，另加 CLS 和 SEP。默认训练全部参数。阶段一 clean 200k 一轮，目标有效批量 32，主干学习率 1.5e-5，分类头和标记学习率 1e-3。阶段二从阶段一最佳模型开始，重置优化器，官方 2159 条三轮，目标有效批量 16，主干学习率 1e-5，分类头和标记学习率 5e-4。为保留整组，每步样本数会浮动。

从最后一层有效 token 均值构造 h。原始头读取 h，去中心化头读取 h 减组均值。两套参数分别训练。损失为全部样本的原始头交叉熵加上成组样本的 0.5 倍去中心化交叉熵。验证默认以 65% 原始 logits 和 35% 去中心化 logits 加权，单例只走原始头。可用 --share 修改混合占比。独立记录两个方案的 BA、正确数和交叉熵。

外部、官方训练、验证、预测各自在本批文本上独立拟合稀疏词 TF-IDF，按余弦相似度分组，阈值 0.18，最多 6 条，整组一起前向和反向。该近似分组控制单卡显存，所用参数尚未调优。没有使用真实题号、来源、作者标签构建分组。prompt_id 仅做固定切分隔离检查。验证和推理依赖同批无标签文本，实际预测应一次传入整份测试集。实验未包含 Mix6 后处理。

## 保存与使用

run/metrics.jsonl 记录原始头 plain 与融合 mixed。run/best_s1.safetensors 和 run/best_s2.safetensors 为两阶段独立最佳完整权重，按 mixed 均衡准确率、再按较低交叉熵选取。540 条验证集反复用于选模，不能视为独立榜分。每次验证还保存 NPZ，含 ids、classes、y、plain、centered、eligible 和 logits。单例的 centered 不用于决策。训练完成会生成 run/done.json。下载 run/ 时可以跳过较大的 resume.pt，若继续训练则必须保留它。

    bash run.sh --predict test.csv --weights run/best_s2.safetensors --output predictions.parquet

输入列 id 和 text，输出列 id 和 model。预测只需要本包脚本、分词器与配置、最佳权重及其同目录 settings.json。未设置自动上传、提交 Kaggle 或关机。数据仅在个人有权使用的私有训练环境内使用，请勿公开分发。

模型来源 https://modelscope.cn/models/microsoft/deberta-v3-large 。数据为项目已有 clean 200k 和 Name That LLM 官方固定划分，摘要见 data/files.json。
