"""Export the third cosine epoch and verify portable inference parity."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from mlp_cosine_kernel.infer import build_tfidf, predict_scores


def main():
    source = Path('kaggle_submission/pool120k_dataset')
    destination = Path('kaggle_submission/mlp_cosine_dataset')
    epoch = Path('artifacts/open_pool_remote/mlp_120k_local/h256_cosine_3epochs/epoch_3')
    reference = pd.read_csv(epoch / 'predictions.csv', dtype={'id': str})
    vocab = json.loads((source / 'vocab.json').read_text())
    with np.load(source / 'portable_model.npz') as linear, np.load(epoch / 'weights.npz') as mlp:
        weights = {**{name: linear[name] for name in ('classes', 'char_idf', 'word_idf')},
                   **{name: mlp[name] for name in mlp.files}}
    x = build_tfidf(reference.text.tolist(), vocab['char_vocab'], vocab['word_vocab'],
                    weights['char_idf'], weights['word_idf'])
    with threadpool_limits(limits=4):
        hidden = predict_scores(x, weights['input.weight'], weights['input.bias'], vocab['alpha'])
        logits = np.maximum(hidden, 0) @ weights['output.weight'].T + weights['output.bias']
    pred = weights['classes'][logits.argmax(1)]
    assert len(pred) == 540 and (pred == reference.predicted_model).all()
    assert (pred == reference.model).sum() == 277
    (destination / 'vocab.json').write_text(json.dumps(vocab, ensure_ascii=False), encoding='utf-8')
    np.savez_compressed(destination / 'portable_model.npz', **weights)
    print('Verified 540/540 predictions, including 277 correct.')


if __name__ == '__main__':
    main()
