"""Remove each prompt's TF-IDF centroid before linear classification.

Validation centroids use unlabeled validation features: a transductive,
group-batch experiment, not independent single-text inference.
"""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.svm import LinearSVC


def center_by_prompt(features, prompts):
    codes, groups = pd.factorize(prompts, sort=True)
    membership = sparse.csr_matrix((np.ones(len(codes)), (np.arange(len(codes)), codes)),
                                   shape=(len(codes), len(groups)))
    counts = np.asarray(membership.sum(axis=0)).ravel()
    means = sparse.diags(1 / counts) @ membership.T @ features
    centered = (features - membership @ means).tocsr()
    centered.eliminate_zeros()
    assert np.max(np.abs((membership.T @ centered).data), initial=0) < 1e-8
    return centered


def main():
    out = Path('artifacts/centered_linear')
    out.mkdir(parents=True, exist_ok=True)
    train = pd.read_csv('artifacts/mlp/train_split.csv')
    valid = pd.read_csv('artifacts/mlp/validation_split.csv')
    assert set(train.prompt_id).isdisjoint(valid.prompt_id)
    assert valid.prompt_id.nunique() == 30
    assert valid.groupby('model').size().eq(30).all()
    metrics = {}
    variants = {
        'char_svm': LinearSVC(C=1, random_state=42, max_iter=5000),
        'word_char_svm': LinearSVC(C=1, random_state=42, max_iter=5000),
        'word_char_logistic': LogisticRegression(C=1, max_iter=1000, random_state=42),
    }
    for name, classifier in variants.items():
        original = joblib.load(f'artifacts/linear/{name}.joblib')
        vectorizer = original['tfidf']
        x_train = center_by_prompt(vectorizer.transform(train.text), train.prompt_id)
        x_valid = center_by_prompt(vectorizer.transform(valid.text), valid.prompt_id)
        classifier.fit(x_train, train.model)
        pred = classifier.predict(x_valid)
        before = original.predict(valid.text)
        metrics[name] = {
            'before_accuracy': accuracy_score(valid.model, before),
            'accuracy': accuracy_score(valid.model, pred),
            'macro_f1': f1_score(valid.model, pred, average='macro'),
            'train_accuracy': classifier.score(x_train, train.model),
            'correct': int(sum(pred == valid.model)),
            'train_prompts': train.prompt_id.nunique(),
            'validation_prompts': valid.prompt_id.nunique(),
            'centering': 'Separate per-prompt training and unlabeled validation centroids; no renormalization',
        }
        report = classification_report(valid.model, pred, output_dict=True, zero_division=0)
        pd.DataFrame(report).T.to_csv(out / f'{name}_report.csv')
        valid.assign(predicted_model=pred).to_csv(out / f'{name}_predictions.csv', index=False)
        labels = classifier.classes_
        pd.DataFrame(confusion_matrix(valid.model, pred, labels=labels), index=labels,
                     columns=labels).to_csv(out / f'{name}_confusion.csv')
        joblib.dump({'tfidf': vectorizer, 'classifier': classifier,
                     'preprocessing': 'center_by_prompt from train_centered_linear.py'},
                    out / f'{name}.joblib')
        (out / 'metrics.json').write_text(json.dumps(metrics, indent=2))
        print(name, metrics[name], flush=True)
    pd.DataFrame(metrics).T.to_csv(out / 'comparison.csv')


if __name__ == '__main__':
    main()
