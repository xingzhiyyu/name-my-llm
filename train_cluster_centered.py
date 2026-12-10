"""Text-only K-Means(30), subtract nearest centroid, then linear classifiers."""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.cluster import KMeans
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.svm import LinearSVC


def subtract_centers(features, centers, assignments):
    return (features - sparse.csr_matrix(centers)[assignments]).tocsr()


def main():
    out = Path('artifacts/cluster_centered')
    out.mkdir(parents=True, exist_ok=True)
    train = pd.read_csv('artifacts/mlp/train_split.csv')
    valid = pd.read_csv('artifacts/mlp/validation_split.csv')
    original = joblib.load('artifacts/linear/word_char_logistic.joblib')
    tfidf = original['tfidf']
    x_train = tfidf.transform(train.text)
    x_valid = tfidf.transform(valid.text)
    # Only training text features enter K-Means. No prompt/model IDs are inputs.
    clusterer = KMeans(n_clusters=30, n_init=10, max_iter=100, random_state=42)
    training_clusters = clusterer.fit_predict(x_train)
    validation_clusters = clusterer.predict(x_valid)
    validation_clusterer = KMeans(n_clusters=30, n_init=10, max_iter=100, random_state=42)
    independent_validation_clusters = validation_clusterer.fit_predict(x_valid)
    print('K-Means fitted; iterations:', clusterer.n_iter_, flush=True)
    train_centered = subtract_centers(x_train, clusterer.cluster_centers_, training_clusters)
    valid_centered = subtract_centers(x_valid, clusterer.cluster_centers_, validation_clusters)
    independent_valid_centered = subtract_centers(x_valid, validation_clusterer.cluster_centers_, independent_validation_clusters)
    valid.assign(cluster=independent_validation_clusters).to_csv(out / 'independent_validation_clusters.csv', index=False)
    valid.assign(cluster=validation_clusters).to_csv(out / 'validation_clusters.csv', index=False)
    train.assign(cluster=training_clusters).to_csv(out / 'training_clusters.csv', index=False)
    joblib.dump({'tfidf': tfidf, 'clusterer': clusterer,
                 'validation_clusterer': validation_clusterer}, out / 'preprocessing.joblib')
    metrics = {}
    for name, classifier in [
        ('svm', LinearSVC(C=1, random_state=42, max_iter=5000)),
        ('logistic', LogisticRegression(C=1, random_state=42, max_iter=1000)),
    ]:
        classifier.fit(train_centered, train.model)
        pred = classifier.predict(valid_centered)
        metrics[name] = {'accuracy': accuracy_score(valid.model, pred),
                         'macro_f1': f1_score(valid.model, pred, average='macro'),
                         'correct': int(sum(pred == valid.model)),
                         'train_accuracy': classifier.score(train_centered, train.model),
                         'clusters': 30, 'centering': 'nearest training K-Means centroid; no renormalization'}
        valid.assign(cluster=validation_clusters, predicted_model=pred).to_csv(out / f'{name}_predictions.csv', index=False)
        report = classification_report(valid.model, pred, output_dict=True, zero_division=0)
        pd.DataFrame(report).T.to_csv(out / f'{name}_report.csv')
        labels = classifier.classes_
        pd.DataFrame(confusion_matrix(valid.model, pred, labels=labels), index=labels,
                     columns=labels).to_csv(out / f'{name}_confusion.csv')
        joblib.dump(classifier, out / f'{name}_classifier.joblib')
        (out / 'metrics.json').write_text(json.dumps(metrics, indent=2))
        print(name, metrics[name], flush=True)
        independent_pred = classifier.predict(independent_valid_centered)
        independent_name = name + '_independent_validation_clusters'
        metrics[independent_name] = {
            'accuracy': accuracy_score(valid.model, independent_pred),
            'macro_f1': f1_score(valid.model, independent_pred, average='macro'),
            'correct': int(sum(independent_pred == valid.model)),
            'clusters': 30,
            'centering': 'Training and unlabeled validation each independently K-Means(30); transductive batch inference',
        }
        valid.assign(cluster=independent_validation_clusters, predicted_model=independent_pred).to_csv(out / f'{independent_name}_predictions.csv', index=False)
        pd.DataFrame(classification_report(valid.model, independent_pred, output_dict=True,
                                           zero_division=0)).T.to_csv(out / f'{independent_name}_report.csv')
        pd.DataFrame(confusion_matrix(valid.model, independent_pred, labels=labels), index=labels,
                     columns=labels).to_csv(out / f'{independent_name}_confusion.csv')
        (out / 'metrics.json').write_text(json.dumps(metrics, indent=2))
        print(independent_name, metrics[independent_name], flush=True)
    pd.DataFrame(metrics).T.to_csv(out / 'comparison.csv')


if __name__ == '__main__':
    main()
