"""Compare explicit punctuation features on the existing held-out prompts."""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPClassifier

from punctuation_features import PunctuationFeatures


def main():
    source = Path('artifacts/mlp')
    out = Path('artifacts/punctuation_mlp')
    out.mkdir(parents=True, exist_ok=True)
    train = pd.read_csv(source / 'train_split.csv')
    valid = pd.read_csv(source / 'validation_split.csv')
    base = joblib.load(source / 'model.joblib')
    extractor = PunctuationFeatures()
    names = extractor.get_feature_names_out()
    raw = pd.DataFrame(extractor.transform(train.text), columns=names)
    raw['model'] = train.model.to_numpy()
    # These summaries use the training split exclusively.
    presence = [n for n in names if n.endswith('_present')]
    raw.groupby('model')[presence].mean().to_csv(out / 'train_punctuation_rates.csv')
    raw.groupby('model')[presence].sum().to_csv(out / 'train_punctuation_counts.csv')
    variants = {
        'punctuation_only': Pipeline([
            ('punctuation', PunctuationFeatures()), ('scale', StandardScaler()),
            ('mlp', MLPClassifier(hidden_layer_sizes=(128,), alpha=0.01,
                                  batch_size=128, max_iter=200, random_state=42)),
        ]),
        'text_plus_punctuation': Pipeline([
            ('features', FeatureUnion([
                ('text', base[:-1]),
                ('punctuation', Pipeline([('extract', PunctuationFeatures()),
                                         ('scale', StandardScaler())])),
            ])),
            ('mlp', MLPClassifier(hidden_layer_sizes=(128,), alpha=0.01,
                                  batch_size=128, max_iter=200, random_state=42)),
        ]),
    }
    results = {}
    for name, pipeline in [('text_baseline', base), *variants.items()]:
        if name != 'text_baseline':
            pipeline.fit(train.text, train.model)
            joblib.dump(pipeline, out / f'{name}.joblib')
        pred = pipeline.predict(valid.text)
        results[name] = {'accuracy': accuracy_score(valid.model, pred),
                         'macro_f1': f1_score(valid.model, pred, average='macro')}
        pd.DataFrame(classification_report(valid.model, pred, output_dict=True,
                                           zero_division=0)).T.to_csv(out / f'{name}_report.csv')
        labels = pipeline.classes_
        pd.DataFrame(confusion_matrix(valid.model, pred, labels=labels),
                     index=labels, columns=labels).to_csv(out / f'{name}_confusion.csv')
        valid.assign(predicted_model=pred).to_csv(out / f'{name}_predictions.csv', index=False)
        print(name, results[name], flush=True)
    (out / 'metrics.json').write_text(json.dumps(results, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
