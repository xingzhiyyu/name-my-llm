"""Full TF-IDF centering/C sweep; supervised class-score geometry.

Only text is used to create the internal group split (K-Means 120), never
prompt_id. Original validation is accessed after train-internal selection.
"""
import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.base import clone
from sklearn.cluster import KMeans
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import normalize

from tune_metric import neighbor_metrics

OUT = Path('artifacts/full_tfidf_tuning')


def centers(x, k):
    km = KMeans(n_clusters=min(k, x.shape[0]), n_init=3, max_iter=100, random_state=42).fit(x)
    return km, sparse.csr_matrix(km.cluster_centers_)[km.labels_]


def shifted(x, centroid_rows, alpha, unit):
    z = (x - alpha * centroid_rows).tocsr()
    return normalize(z) if unit else z


def score_embedding(scores):
    return normalize(scores - scores.mean(axis=1, keepdims=True))


def cluster_count(scheme, n):
    return 30 if scheme == 'fixed30' else max(2, round(n / int(scheme)))


def mean_rows(matrix, groups):
    codes, _ = pd.factorize(groups, sort=True)
    counts = np.bincount(codes)
    membership = sparse.csr_matrix((np.ones(len(codes)), (codes, np.arange(len(codes)))),
                                   shape=(len(counts), len(codes)))
    return ((membership @ matrix) / counts[:, None])[codes]


def centered_kernel(kernel, row_groups, col_groups, alpha):
    col_means = mean_rows(kernel.T, col_groups).T
    return kernel - alpha * mean_rows(kernel, row_groups) - alpha * col_means + alpha**2 * mean_rows(col_means, row_groups)


def exact_linear_coordinates(kaa, kba):
    # Preserve every nonzero training direction: no low-dimensional SVD truncation.
    eigenvalues, eigenvectors = np.linalg.eigh((kaa + kaa.T) / 2)
    keep = eigenvalues > max(eigenvalues.max() * 1e-12, 1e-12)
    roots = np.sqrt(eigenvalues[keep])
    vectors = eigenvectors[:, keep]
    return vectors * roots, (kba @ vectors) / roots


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    frame = pd.read_csv('artifacts/mlp/train_split.csv')
    template = joblib.load('artifacts/linear/word_char_logistic.joblib')['tfidf']
    # Text-only groups isolate approximately similar topics for internal evaluation.
    split_path = OUT / 'internal_split.csv'
    if split_path.exists() and pd.read_csv(split_path).id.tolist() == frame.id.tolist():
        grouping = pd.read_csv(split_path).internal_group.to_numpy()
    else:
        grouping = KMeans(n_clusters=120, n_init=3, max_iter=100, random_state=42).fit_predict(template.transform(frame.text))
    a, b = next(GroupShuffleSplit(n_splits=1, test_size=.2, random_state=42).split(frame, groups=grouping))
    fit, probe = frame.iloc[a], frame.iloc[b]
    frame.assign(internal_group=grouping, internal_split=np.where(np.isin(np.arange(len(frame)), a), 'fit', 'probe')).to_csv(OUT / 'internal_split.csv', index=False)
    y, yp = fit.model.to_numpy(), probe.model.to_numpy()
    tfidf = clone(template)
    xa = tfidf.fit_transform(fit.text)
    xb = tfidf.transform(probe.text)
    raw_aa, raw_ba, raw_bb = (xa @ xa.T).toarray(), (xb @ xa.T).toarray(), (xb @ xb.T).toarray()
    rows = []
    for scheme in ['fixed30', '36', '18']:
        ka, kb = cluster_count(scheme, len(fit)), cluster_count(scheme, len(probe))
        km_a, _ = centers(xa, ka)
        km_b, _ = centers(xb, kb)
        for alpha in [.5, 1.0, 1.5]:
            aa = centered_kernel(raw_aa, km_a.labels_, km_a.labels_, alpha)
            ba = centered_kernel(raw_ba, km_b.labels_, km_a.labels_, alpha)
            bb = centered_kernel(raw_bb, km_b.labels_, km_b.labels_, alpha)
            for unit in [False, True]:
                if unit:
                    na = np.sqrt(np.maximum(np.diag(aa), 1e-15))
                    nb = np.sqrt(np.maximum(np.diag(bb), 1e-15))
                    za, zb = exact_linear_coordinates(aa / na[:, None] / na[None, :], ba / nb[:, None] / na[None, :])
                else:
                    za, zb = exact_linear_coordinates(aa, ba)
                for c in [.1, 1.0, 10.0]:
                    clf = LogisticRegression(C=c, max_iter=500, random_state=42).fit(za, y)
                    ea, eb = score_embedding(clf.decision_function(za)), score_embedding(clf.decision_function(zb))
                    pred = clf.predict(zb)
                    r = {'scheme': scheme, 'fit_clusters': ka, 'probe_clusters': kb,
                         'alpha': alpha, 'unit': unit, 'C': c,
                         **neighbor_metrics(ea, y, eb, yp),
                         'accuracy': accuracy_score(yp, pred),
                         'macro_f1': f1_score(yp, pred, average='macro')}
                    rows.append(r)
                    pd.DataFrame(rows).to_csv(OUT / 'sweep.csv', index=False)
                    print(r, flush=True)
                del za, zb
    # Objective: same-model neighborhood in internal held-out data, then accuracy.
    best = max(rows, key=lambda r: (r['neighbor10_macro'], r['accuracy']))
    (OUT / 'selected_config.json').write_text(json.dumps(best, indent=2))
    print('SELECTED', best, flush=True)
    final_tfidf = clone(template)
    x = final_tfidf.fit_transform(frame.text)
    train_km, ct = centers(x, cluster_count(best['scheme'], len(frame)))
    z = shifted(x, ct, best['alpha'], best['unit'])
    classifier = LogisticRegression(C=best['C'], max_iter=500, random_state=42).fit(z, frame.model)
    train_scores = score_embedding(classifier.decision_function(z))
    # Only now access the original validation set.
    valid = pd.read_csv('artifacts/mlp/validation_split.csv')
    xv = final_tfidf.transform(valid.text)
    valid_km, cv = centers(xv, cluster_count(best['scheme'], len(valid)))
    zv = shifted(xv, cv, best['alpha'], best['unit'])
    valid_scores = score_embedding(classifier.decision_function(zv))
    pred = classifier.predict(zv)
    result = {'selected': best, 'train_rows': len(frame), 'validation_rows': len(valid),
              'train_clusters': train_km.n_clusters, 'validation_clusters': valid_km.n_clusters,
              'train_neighbors': neighbor_metrics(train_scores, frame.model.to_numpy(), train_scores, frame.model.to_numpy(), True),
              'validation_neighbors_to_train': neighbor_metrics(train_scores, frame.model.to_numpy(), valid_scores, valid.model.to_numpy()),
              'validation_accuracy': accuracy_score(valid.model, pred),
              'validation_macro_f1': f1_score(valid.model, pred, average='macro')}
    np.save(OUT / 'train_score_vectors.npy', train_scores)
    np.save(OUT / 'validation_score_vectors.npy', valid_scores)
    valid.assign(predicted_model=pred).to_csv(OUT / 'predictions.csv', index=False)
    joblib.dump({'tfidf': final_tfidf, 'classifier': classifier, 'train_clusterer': train_km,
                 'validation_clusterer': valid_km, 'config': best}, OUT / 'model.joblib')
    (OUT / 'metrics.json').write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2), flush=True)


if __name__ == '__main__':
    main()
