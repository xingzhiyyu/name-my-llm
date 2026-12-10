"""Cache local CPU embeddings and compare on the fixed prompt split."""
import argparse
import hashlib
import json
import time
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from sentence_transformers import SentenceTransformer
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from punctuation_features import PunctuationFeatures


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--models', nargs='+', default=['Qwen/Qwen3-Embedding-0.6B', 'BAAI/bge-m3'])
    parser.add_argument('--max-length', type=int, default=512)
    parser.add_argument('--batch-size', type=int, default=8)
    args = parser.parse_args()
    torch.set_num_threads(4)
    train = pd.read_csv('artifacts/mlp/train_split.csv')
    valid = pd.read_csv('artifacts/mlp/validation_split.csv')
    df = pd.concat([train, valid], ignore_index=True)
    texts = df.text.tolist()
    fingerprint = hashlib.sha256(df.to_csv(index=False).encode()).hexdigest()
    n = len(train)
    base = joblib.load('artifacts/mlp/model.joblib')
    text_features = base[:-1].transform(df.text)
    punctuation = PunctuationFeatures().transform(df.text)
    for model_id in args.models:
        out = Path('artifacts/embeddings') / model_id.split('/')[-1]
        out.mkdir(parents=True, exist_ok=True)
        metadata_path = out / 'embedding_metadata.json'
        key = {'model': model_id, 'max_length': args.max_length, 'fingerprint': fingerprint,
               'prompt': None, 'device': 'cpu', 'normalized': True}
        embeddings_path = out / 'embeddings.npy'
        if embeddings_path.exists() and metadata_path.exists() and json.loads(metadata_path.read_text()) == key:
            embeddings = np.load(embeddings_path)
        else:
            print(f'Loading {model_id}', flush=True)
            model = SentenceTransformer(model_id, cache_folder='.model_cache', device='cpu')
            model.max_seq_length = args.max_length
            lengths = [len(ids) for ids in model.tokenizer(texts, truncation=False)['input_ids']]
            (out / 'token_lengths.json').write_text(json.dumps({
                'max_tokens': max(lengths), 'truncated_rows': sum(x > args.max_length for x in lengths),
                'total_rows': len(lengths)}))
            chunks = []
            started = time.time()
            for start in range(0, len(texts), 64):
                chunks.append(model.encode(texts[start:start+64], batch_size=args.batch_size,
                                           normalize_embeddings=True, show_progress_bar=False))
                print(f'{model_id}: {min(start+64,len(texts))}/{len(texts)} '
                      f'({time.time()-started:.0f}s)', flush=True)
            embeddings = np.concatenate(chunks)
            # Invalidate metadata first so interrupted writes cannot reuse stale keys.
            metadata_path.unlink(missing_ok=True)
            np.save(embeddings_path, embeddings)
            metadata_path.write_text(json.dumps(key, indent=2))
            del model
        variants = {
            'embedding': embeddings,
            'embedding_punctuation': np.hstack([embeddings, punctuation]),
            'embedding_text_punctuation': np.hstack([embeddings, text_features, punctuation]),
        }
        metrics = {}
        for name, features in variants.items():
            estimator = make_pipeline(StandardScaler(), MLPClassifier(
                hidden_layer_sizes=(128,), alpha=0.01, batch_size=128,
                max_iter=200, random_state=42))
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter('always', ConvergenceWarning)
                estimator.fit(features[:n], train.model)
            pred = estimator.predict(features[n:])
            metrics[name] = {'accuracy': accuracy_score(valid.model, pred),
                             'macro_f1': f1_score(valid.model, pred, average='macro'),
                             'train_accuracy': estimator.score(features[:n], train.model),
                             'iterations': estimator[-1].n_iter_,
                             'warnings': [str(w.message) for w in caught]}
            joblib.dump(estimator, out / f'{name}_classifier.joblib')
            valid.assign(predicted_model=pred).to_csv(out / f'{name}_predictions.csv', index=False)
            pd.DataFrame(classification_report(valid.model, pred, output_dict=True,
                                               zero_division=0)).T.to_csv(out / f'{name}_report.csv')
            labels = estimator.classes_
            pd.DataFrame(confusion_matrix(valid.model, pred, labels=labels), index=labels,
                         columns=labels).to_csv(out / f'{name}_confusion.csv')
            print(model_id, name, metrics[name], flush=True)
            (out / 'metrics.json').write_text(json.dumps(metrics, indent=2))


if __name__ == '__main__':
    main()
