"""TF-IDF with linear classifiers on the existing fixed prompt split."""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.svm import LinearSVC


def vectorizer(kind):
    if kind == 'char':
        return TfidfVectorizer(analyzer='char', ngram_range=(2, 5),
                               max_features=50000, min_df=2, sublinear_tf=True,
                               dtype=np.float64)
    return TfidfVectorizer(analyzer='word', ngram_range=(1, 2),
                           max_features=30000, min_df=2, sublinear_tf=True)


def main():
    out = Path('artifacts/linear')
    out.mkdir(parents=True, exist_ok=True)
    train = pd.read_csv('artifacts/mlp/train_split.csv')
    valid = pd.read_csv('artifacts/mlp/validation_split.csv')
    assert set(train.prompt_id).isdisjoint(valid.prompt_id)
    assert valid.groupby('model').size().eq(30).all()
    variants = {
        'char_svm': (vectorizer('char'), LinearSVC(C=1, random_state=42, max_iter=5000)),
        'word_char_svm': (FeatureUnion([('char', vectorizer('char')), ('word', vectorizer('word'))]),
                          LinearSVC(C=1, random_state=42, max_iter=5000)),
        'word_char_logistic': (FeatureUnion([('char', vectorizer('char')), ('word', vectorizer('word'))]),
                               LogisticRegression(C=1, max_iter=1000, random_state=42)),
    }
    metrics = {}
    for name, (features, classifier) in variants.items():
        pipeline = Pipeline([('tfidf', features), ('classifier', classifier)])
        pipeline.fit(train.text, train.model)
        pred = pipeline.predict(valid.text)
        metrics[name] = {'accuracy': accuracy_score(valid.model, pred),
                         'macro_f1': f1_score(valid.model, pred, average='macro'),
                         'train_accuracy': pipeline.score(train.text, train.model),
                         'train_rows': len(train), 'validation_rows': len(valid)}
        joblib.dump(pipeline, out / f'{name}.joblib')
        valid.assign(predicted_model=pred).to_csv(out / f'{name}_predictions.csv', index=False)
        pd.DataFrame(classification_report(valid.model, pred, output_dict=True,
                                           zero_division=0)).T.to_csv(out / f'{name}_report.csv')
        labels = pipeline.classes_
        pd.DataFrame(confusion_matrix(valid.model, pred, labels=labels), index=labels,
                     columns=labels).to_csv(out / f'{name}_confusion.csv')
        (out / 'metrics.json').write_text(json.dumps(metrics, indent=2))
        print(name, metrics[name], flush=True)
    pd.DataFrame(metrics).T.to_csv(out / 'comparison.csv')


if __name__ == '__main__':
    main()
