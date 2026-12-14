# DeBERTa-v3-base 双标记实验

复用 ModernBERT 与 Qwen8B 的 v20 clean 200k。原始池 348,023 行，硬过滤后 321,421 行。data.py 校验三个 parquet 的 SHA-256、文本去重、官方按题切分和标签集合。模型仅使用文本。

marks.py 将词表和短语匹配到原文字符区间，再按 SentencePiece 的字符偏移对齐。词汇通道覆盖限定词、代词、助动词、介词、连接词、语气词、否定词和缩写。表面形式通道覆盖换行、制表符、多余空格、特殊空白、NFKC 变化候选、UNK 和字节回退。每个 token 每个通道最多一个类别。多义词会有误标，词表无法证明原模型忽略了特定词。官方训练集可运行 `.venv/bin/python deberta_marked/preview.py` 生成预览。

原始词嵌入冻结。两个零初始化可训练标记向量相加后随词嵌入一起送入模型，保留原序列长度。超过 510 个正文 token 时保留前 382、后 128，另加 CLS、SEP。Stage 1 训练 1 轮，有效批量 32。Stage 2 从 Stage 1 最后一步重置优化器，训练 3 轮，有效批量 16。按 540 条验证集均衡准确率选各阶段最佳，同分取交叉熵较低者。该集已重复用于选模。

新建空白 Colab L4 后执行以下命令。更换实例时需同步更新 transfer.sh 与 backup.py 的实例检查。

```bash
bash deberta_marked/prepare.sh ntl-mark-l4
.venv/bin/python deberta_marked/start.py
.venv/bin/python deberta_marked/backup.py
```

推理必须使用对应目录的 marks.py、model.py 和 marks.pt。使用 sentencepiece==0.2.3、transformers==4.57.6。在训练脚本所在目录运行以下代码，参数 folder 指向已下载的最佳模型目录。

```python
import json, torch
from pathlib import Path
from marks import Marker
from model import Classifier

def predict(folder, texts):
    folder = Path(folder)
    labels = json.loads((folder/'settings.json').read_text())['labels']
    model = Classifier(folder, labels).cuda().eval()
    marker = Marker(folder/'spm.model')
    rows = [torch.tensor(marker.encode(t)[0]) for t in texts]
    batch = torch.nn.utils.rnn.pad_sequence(rows, batch_first=True)
    with torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16):
        return labels, model(batch.cuda()).float().cpu()
```
