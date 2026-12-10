"""Predict the originating model with the best 120k DeBERTa checkpoint."""
import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

INPUT = Path('/kaggle/input')
OWNER = 'xingzhiyu111'
COMPETITION = 'name-that-llm'
DATASET = 'name-that-llm-deberta-pool120k-weights'
BATCH_SIZE = 12


def resolve_input(filename, direct_paths):
    for folder in direct_paths:
        path = folder / filename
        if path.is_file():
            return path
    matches = sorted(INPUT.rglob(filename))
    if len(matches) != 1:
        raise FileNotFoundError(f'Expected a single {filename}, found {matches}')
    return matches[0]


def predict(texts, folder):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    tokenizer = AutoTokenizer.from_pretrained(folder, use_fast=False, local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(
        folder, local_files_only=True,
    ).to(device).eval()
    classes = np.asarray([model.config.id2label[i] for i in range(model.config.num_labels)])
    order = np.argsort(texts.str.len().to_numpy(), kind='stable')
    predicted = np.empty(len(texts), dtype=np.int64)

    with torch.inference_mode():
        for start in range(0, len(order), BATCH_SIZE):
            indices = order[start:start + BATCH_SIZE]
            tokens = tokenizer(
                texts.iloc[indices].tolist(), padding=True, pad_to_multiple_of=8,
                truncation=False, return_token_type_ids=False, return_tensors='pt',
            )
            scores = model(**tokens.to(device)).logits
            predicted[indices] = scores.argmax(dim=-1).cpu().numpy()

    return classes[predicted]


def main():
    if 'LOCAL_TEST_CSV' in os.environ:
        test_path = Path(os.environ['LOCAL_TEST_CSV'])
    else:
        test_path = resolve_input('test.csv', [INPUT / COMPETITION, INPUT / 'competitions' / COMPETITION])
    if 'LOCAL_DEBERTA_DIR' in os.environ:
        folder = Path(os.environ['LOCAL_DEBERTA_DIR'])
    else:
        folder = resolve_input(
            'model.safetensors', [INPUT / DATASET, INPUT / 'datasets' / OWNER / DATASET],
        ).parent
    test = pd.read_csv(test_path, dtype={'id': str})
    predicted = predict(test.text.fillna(''), folder)
    assert test.id.is_unique
    output = Path(os.environ.get('LOCAL_OUTPUT_PARQUET', '/kaggle/working/submission.parquet'))
    output.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({'id': test.id, 'model': predicted}).to_parquet(output, index=False)
    print(f'Wrote {len(predicted)} predictions to {output}', flush=True)


if __name__ == '__main__':
    main()
