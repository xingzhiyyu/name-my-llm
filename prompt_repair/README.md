# 用文本近邻修补不完整的回答分组

在现有 `extract_prompt_clusters_sparse` 和 `apply_prompt_dp_logprobs` 之间调用，保留原来的打分和 DP 参数。该目录只用于本地实验，未修改提交版 Notebook。

```python
from prompt_repair.repair import repair

groups = repair(texts, groups)
```

传入与预测矩阵行顺序一致的文本列表，以及由文本推断的行号分组。行号只用于索引。每组至多 18 条。禁止向修补器传题号、模型标签或已知题目顺序。

## 合并条件

- 超过一半的回答已在至少 12 条的组内时才启动。否则原样保留分组。
- 在当前批次用英文词和双词短语建立 TF-IDF。两条回答须互为近邻、相似度达标，并有至少两个共同近邻。
- 保留完整组。已有至少 4 条的两个原组不能合并。对合并后的组，要求每个成员至少 75% 的有效近邻相似度来自组内。未达到 12 条或有争议的组撤回到原分组。
- 仍然可能漏组或保留原分组的错误。组间竞争检查针对相近主题设计，不能保证隐藏集纯度。

## 复现

在项目根目录运行，需要本项目本地的预测缓存、2159/540 划分和线性模型词表。

```sh
.venv/bin/python -m unittest prompt_repair.test_repair
.venv/bin/python -m prompt_repair.evaluate
.venv/bin/python -m prompt_repair.evaluate --initial
```

输出在 `artifacts/prompt_repair/`。初版输出在其 `initial/` 子目录。对照组沿用同一份概率缓存和同一组 DP 参数。压力测试随机删除回答，重新推断文本分组，固定上游概率，只对发生变化的组重算 DP。它只检验分组修补这一步。不同种子共享同一批文本，不能当作独立数据集。

`s8000_old` 为原六模型缓存，`hold_e2_replace` 为换用 Qwen8B-Depth、使用 hold_e2 版 Gemma 的缓存。不能把两行之间的分差归因于本模块。题号只用于划分隔离检查和输出后的误配统计。两个划分都用于探索和排错，不能当作未触碰的独立盲测。

`peer_style` 是独立的 Gemini 3.7/3.8 Flash 判别实验，单独在 DP 前评估，未用于分组或最终分数。
