"""Remote-only input audit; do not use pool-derived train matching weights."""
import hashlib
import json
import re
import zipfile
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq


def fingerprint(text):
    return hashlib.sha256(re.sub(r'\s+', ' ', text).strip().casefold().encode()).hexdigest()


def main():
    root = Path(__file__).resolve().parent
    data = root / 'data'
    data.mkdir(exist_ok=True)
    with zipfile.ZipFile(root / 'name-that-llm-open-pool-v18.zip') as archive:
        for name in ['ntl_open_pool.parquet', 'per_model.csv', 'sources.csv', 'source_protocol.csv']:
            archive.extract(name, data)
    file = data / 'ntl_open_pool.parquet'
    schema = pq.read_schema(file)
    print('SCHEMA', schema, flush=True)
    columns = [c for c in ['id', 'text', 'model', 'prompt_canon', 'source_dataset', 'gen_reasoning',
                           'flag_gemini37_routing_risk', 'flag_near_train_prompt', 'flag_train_prompt_regen']
               if c in schema.names]
    pool = pd.read_parquet(file, columns=columns)
    official = pd.read_csv(root / 'train.csv')
    train = pd.read_csv(root / 'train_split.csv')
    valid = pd.read_csv(root / 'validation_split.csv')
    assert len(train) == 2159 and len(valid) == 540
    assert set(train.id).isdisjoint(valid.id)
    assert set(train.prompt_id).isdisjoint(valid.prompt_id)
    labels = sorted(official.model.unique())
    report = {'pool_rows_raw': len(pool), 'source': 'crtproduction/name-that-llm-open-pool',
              'release': 'v18', 'kaggle_version': 20, 'license': 'CC BY-SA 4.0',
              'official_train': len(train), 'official_holdout': len(valid),
              'columns_read': columns, 'raw_counts': pool.model.value_counts().sort_index().to_dict()}
    keep = pool.text.notna() & pool.model.isin(labels)
    for flag in ['flag_gemini37_routing_risk', 'flag_near_train_prompt', 'flag_train_prompt_regen']:
        if flag in pool:
            report[flag] = int(pool[flag].fillna(False).astype(bool).sum())
            keep &= ~pool[flag].fillna(False).astype(bool)
    pool['text_hash'] = pool.text.fillna('').map(fingerprint)
    official_hashes = set(official.text.map(fingerprint))
    overlap = pool.text_hash.isin(official_hashes)
    report['normalized_exact_official_overlap'] = int(overlap.sum())
    keep &= ~overlap
    conflict = pool.groupby('text_hash').model.nunique()
    conflict_hashes = set(conflict[conflict > 1].index)
    report['conflicting_label_rows'] = int(pool.text_hash.isin(conflict_hashes).sum())
    keep &= ~pool.text_hash.isin(conflict_hashes)
    clean = pool[keep].drop_duplicates('text_hash').copy()
    report['pool_rows_clean'] = len(clean)
    report['clean_counts'] = clean.model.value_counts().sort_index().to_dict()
    report['sources'] = int(clean.source_dataset.nunique())
    report['recovered_prompt_groups'] = int(clean.prompt_canon.nunique())
    report['missing_prompt_groups'] = int(clean.prompt_canon.isna().sum() + clean.prompt_canon.eq('').sum())
    report['official_label_set_matches'] = set(clean.model) == set(labels)
    clean.to_parquet(data / 'clean_pool.parquet', index=False)
    # Deterministic 1,000/class pilot; all approved clean rows remain in full training.
    pilot = clean.groupby('model', group_keys=False).sample(n=1000, random_state=42)
    pilot.to_parquet(data / 'pilot_18k.parquet', index=False)
    (root / 'audit.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps(report, indent=2), flush=True)


if __name__ == '__main__':
    main()
