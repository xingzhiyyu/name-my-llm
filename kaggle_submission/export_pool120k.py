"""Export and validate the 120k winner without sklearn pickle dependencies."""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from pool120k_kernel.infer import build_tfidf, predict_scores

ROOT = Path('artifacts/open_pool_remote')
OUT = Path('kaggle_submission/pool120k_dataset')


def main():
    holdout = ROOT / 'strength_size_sweep/holdout'
    prep = ROOT / 'results/preprocessing'
    tfidf = joblib.load(prep / 'tfidf.joblib')
    vectors = dict(tfidf.transformer_list)
    vocab = {f'{name}_vocab': {token: int(index) for token, index in vec.vocabulary_.items()}
             for name, vec in vectors.items()}
    vocab['alpha'] = json.loads((holdout / 'metrics.json').read_text())['config']['alpha']
    restored = pd.read_csv(holdout / 'predictions.csv', dtype={'id': str})
    classes = np.array(sorted(restored.model.unique()))
    with np.load(holdout / 'weights.npz') as weights:
        coef, bias = weights['w'].T.copy(), weights['bias']
    char_idf, word_idf = (vectors[name].idf_.astype(np.float32) for name in ('char', 'word'))
    x = build_tfidf(restored.text.tolist(), vocab['char_vocab'], vocab['word_vocab'], char_idf, word_idf)
    diff = abs(x - tfidf.transform(restored.text)).max()
    assert diff < 1e-6, diff
    with threadpool_limits(limits=4):
        scores = predict_scores(x, coef, bias, vocab['alpha'])
    parity = np.count_nonzero(classes[scores.argmax(1)] == restored.predicted_model)
    print(f'Portable CPU prediction parity: {parity}/{len(restored)}, TF-IDF max diff {diff:.2g}')
    assert parity == len(restored)
    (OUT / 'vocab.json').write_text(json.dumps(vocab, ensure_ascii=False), encoding='utf-8')
    np.savez_compressed(OUT / 'portable_model.npz', char_idf=char_idf, word_idf=word_idf,
                        coef=coef, intercept=bias, classes=classes)


if __name__ == '__main__':
    main()
