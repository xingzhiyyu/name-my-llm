import hashlib
import json
from pathlib import Path

import pyarrow.parquet as pq
import torch

INSTRUCTION = 'Identify the language model that generated the text based on its writing style.'


def format_native(text: str) -> str:
    return f'Instruct: {INSTRUCTION}\nQuery: {text}'


def load(folder):
    report = json.loads((folder / 'clean_200k_report.json').read_text())
    data = []
    for key, n in zip(['pool_200k', 'official_train_2159', 'official_val_540'], [200000, 2159, 540]):
        item = report['files'][key]
        path = folder / Path(item['path']).name
        assert hashlib.sha256(path.read_bytes()).hexdigest() == item['sha256']
        columns = ['id', 'text', 'model'] + (['prompt_id'] if n < 3000 else [])
        rows = pq.read_table(path, columns=columns).to_pylist()
        assert len(rows) == n
        data.append(rows)
    pool, train, val = data
    assert not {r['prompt_id'] for r in train} & {r['prompt_id'] for r in val}
    assert len({r['id'] for r in train + val}) == 2699
    texts = {r['text'].strip() for r in pool}
    assert len(texts) == len(pool) and texts.isdisjoint(r['text'].strip() for r in train + val)
    labels = sorted({r['model'] for r in train})
    assert len(labels) == 18 and all({r['model'] for r in rows} == set(labels) for rows in data)
    return pool, train, val, labels


def encode(rows, tokenizer, labels, max_length=512):
    eos_pool_id = tokenizer.pad_token_id
    assert isinstance(eos_pool_id, int), 'Expected <|endoftext|> pad_token_id'
    xs = []
    for i in range(0, len(rows), 512):
        part = rows[i:i + 512]
        texts = [format_native(str(r['text'])) for r in part]
        batch = tokenizer(
            texts,
            truncation=True,
            max_length=max_length,
            add_special_tokens=True,
            return_attention_mask=False,
        )['input_ids']
        for ids in batch:
            assert ids
            if ids[-1] != eos_pool_id:
                ids = ids[:max_length - 1] + [eos_pool_id]
            assert len(ids) <= max_length and ids[-1] == eos_pool_id
            xs.append(torch.tensor(ids, dtype=torch.long))
    ys = torch.tensor([labels.index(r['model']) for r in rows], dtype=torch.long)
    prompts = [r.get('prompt_id', '') for r in rows]
    return xs, ys, prompts
