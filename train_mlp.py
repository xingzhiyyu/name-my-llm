"""Text-only MLP baseline; hold out 30 shared prompts per model."""
import argparse
import json
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.decomposition import TruncatedSVD
from sklearn.exceptions import ConvergenceWarning
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', default='train.csv')
    parser.add_argument('--output', default='artifacts/mlp')
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(args.data)
    if df[['id', 'prompt_id', 'text', 'model']].isna().any().any():
        raise ValueError('Input contains missing values')
    if df.duplicated(['model', 'prompt_id']).any():
        raise ValueError('Expected one answer per model and prompt')
    classes = sorted(df.model.unique())
    common = sorted(set.intersection(*(set(g.prompt_id) for _, g in df.groupby('model'))))
    if len(common) < 31:
        raise ValueError('Need at least 31 shared prompts for this split')
    held_out = np.random.default_rng(args.seed).choice(common, 30, replace=False)
    valid = df[df.prompt_id.isin(held_out)].copy()
    train = df[~df.prompt_id.isin(held_out)].copy()
    assert valid.groupby('model').size().eq(30).all()
    assert set(train.prompt_id).isdisjoint(valid.prompt_id)
    assert set(train.id).isdisjoint(valid.id)
    train.to_csv(out / 'train_split.csv', index=False)
    valid.to_csv(out / 'validation_split.csv', index=False)
    print(f'Train: {len(train)}, validation: {len(valid)}, classes: {len(classes)}', flush=True)
    # Fit every learned transformation exclusively on training text.
    pipeline = Pipeline([
        ('tfidf', TfidfVectorizer(analyzer='char', ngram_range=(2, 5),
                                 max_features=20000, min_df=2, sublinear_tf=True,
                                 dtype=np.float32)),
        ('svd', TruncatedSVD(n_components=256, n_iter=5, random_state=args.seed)),
        ('scale', StandardScaler()),
        ('mlp', MLPClassifier(hidden_layer_sizes=(128,), activation='relu',
                              alpha=0.01, batch_size=128, max_iter=200,
                              random_state=args.seed, early_stopping=False)),
    ])
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always', ConvergenceWarning)
        pipeline.fit(train.text, train.model)
    predictions = pipeline.predict(valid.text)
    report = classification_report(valid.model, predictions, labels=classes,
                                   output_dict=True, zero_division=0)
    metrics = {
        'seed': args.seed, 'split': '30 shared prompt IDs per class',
        'train_rows': len(train), 'validation_rows': len(valid),
        'train_counts': train.model.value_counts().sort_index().to_dict(),
        'validation_counts': valid.model.value_counts().sort_index().to_dict(),
        'validation_prompt_ids': sorted(held_out.tolist()),
        'accuracy': accuracy_score(valid.model, predictions),
        'macro_f1': f1_score(valid.model, predictions, average='macro'),
        'iterations': pipeline['mlp'].n_iter_,
        'warnings': [str(w.message) for w in caught],
        'classification_report': report,
    }
    (out / 'metrics.json').write_text(json.dumps(metrics, indent=2), encoding='utf-8')
    pd.DataFrame(report).T.to_csv(out / 'classification_report.csv')
    pd.DataFrame(confusion_matrix(valid.model, predictions, labels=classes),
                 index=classes, columns=classes).to_csv(out / 'confusion_matrix.csv')
    valid.assign(predicted_model=predictions).to_csv(out / 'predictions.csv', index=False)
    joblib.dump(pipeline, out / 'model.joblib')
    print(json.dumps({k: metrics[k] for k in ['accuracy', 'macro_f1', 'iterations', 'warnings']}, indent=2))


if __name__ == '__main__':
    main()
