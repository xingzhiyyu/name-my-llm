"""Extend the 81k Open Pool run with balanced, full-length examples."""
from pathlib import Path

import pandas as pd
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / 'artifacts/deberta_gpuhome'
prior = pd.read_parquet(RUN / 'pool81k_inputs/train.parquet')
valid = pd.read_csv(RUN / 'inputs/validation_split.csv')
pool = pd.read_parquet(
    ROOT / 'data_sources/open_pool_v18/ntl_open_pool.parquet',
    columns=['id', 'model', 'text', 'flag_kb_proxy_after_ruling'],
)
pool = pool.loc[~pool.flag_kb_proxy_after_ruling & ~pool.id.isin(prior.id)
                & ~pool.text.isin(pd.concat([prior.text, valid.text]))]
tokenizer = AutoTokenizer.from_pretrained(ROOT / '.model_cache/deberta-v3-base',
                                         local_files_only=True, use_fast=False)
count = prior.model.value_counts()
groups = {label: group.sample(frac=1, random_state=42).reset_index(drop=True)
          for label, group in pool.groupby('model')}
selected = {label: [] for label in groups}
offsets = dict.fromkeys(groups, 0)
remaining = 120000 - int(prior.origin.eq('open_pool').sum())
while remaining:
    available = [label for label in sorted(groups) if offsets[label] < len(groups[label])]
    if not available:
        raise RuntimeError('Insufficient full-length records')
    for label in sorted(available, key=lambda name: count[name] + len(selected[name])):
        if not remaining:
            break
        group = groups[label]
        start = offsets[label]
        size = min(256, remaining, len(group) - start)
        batch = group.iloc[start:start+size]
        tokens = tokenizer(batch.text.tolist(), truncation=False, return_attention_mask=False)
        selected[label].extend(batch.index[[len(ids) <= 512 for ids in tokens.input_ids]].tolist())
        offsets[label] += size
        remaining = 120000 - int(prior.origin.eq('open_pool').sum()) - sum(map(len, selected.values()))
extra = pd.concat([groups[label].loc[indices, ['id', 'model', 'text']]
                   for label, indices in selected.items()]).assign(origin='open_pool')
train = pd.concat([prior, extra], ignore_index=True)
assert len(train) == 122159 and train.id.is_unique and set(train.text).isdisjoint(valid.text)
target = RUN / 'pool120k_inputs'
target.mkdir(exist_ok=True)
train.to_parquet(target / 'train.parquet', index=False)
print(train.groupby(['origin', 'model']).size().to_string())
