"""Train-only hyperparameter search for model-neighbor purity.

prompt_id is never consumed. The original validation set is read only after
selection, for one final evaluation. Unlabeled batches cluster independently.
"""
import json
import time
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.cluster import KMeans
from sklearn.decomposition import TruncatedSVD
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, silhouette_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import NeighborhoodComponentsAnalysis, NearestNeighbors
from sklearn.preprocessing import StandardScaler, normalize


OUT = Path('artifacts/metric_tuning')


def cluster(x, k):
    km = KMeans(n_clusters=k, n_init=5, max_iter=100, random_state=42)
    ids = km.fit_predict(x)
    return km, km.cluster_centers_[ids]


def shift(x, centers, alpha, unit):
    z = x - alpha * centers
    return normalize(z) if unit else z


def neighbor_metrics(ref, ref_y, query, query_y, self_query=False):
    # Explicit query includes self; remove it for training measurements.
    ids = NearestNeighbors(n_neighbors=11 if self_query else 10).fit(ref).kneighbors(query, return_distance=False)
    if self_query:
        ids = np.array([[j for j in row if j != i][:10] for i, row in enumerate(ids)])
    matches = (ref_y[ids] == query_y[:, None]).mean(axis=1)
    macro = np.mean([matches[query_y == label].mean() for label in np.unique(query_y)])
    gpt_mask = np.char.startswith(query_y.astype(str), 'gpt-')
    return {'neighbor10_macro': float(macro),
            'gpt_neighbor10': float(matches[gpt_mask].mean())}


def measure(train, probe, train_y, probe_y):
    clf = LogisticRegression(C=1, max_iter=1000, random_state=42).fit(train, train_y)
    pred = clf.predict(probe)
    return {**neighbor_metrics(train, train_y, probe, probe_y),
            'accuracy': accuracy_score(probe_y, pred),
            'macro_f1': f1_score(probe_y, pred, average='macro')}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    frame = pd.read_csv('artifacts/mlp/train_split.csv')
    a, b = train_test_split(np.arange(len(frame)), test_size=0.2, stratify=frame.model, random_state=42)
    fit, probe = frame.iloc[a], frame.iloc[b]
    frame.assign(internal_split=np.where(np.isin(np.arange(len(frame)), a), 'fit', 'probe')).to_csv(OUT / 'internal_split.csv', index=False)
    labels_a, labels_b = fit.model.to_numpy(), probe.model.to_numpy()
    tfidf = clone(joblib.load('artifacts/linear/word_char_logistic.joblib')['tfidf'])
    fa = tfidf.fit_transform(fit.text)
    fb = tfidf.transform(probe.text)
    svd = TruncatedSVD(n_components=64, random_state=42)
    xa = svd.fit_transform(fa)
    xb = svd.transform(fb)
    rows = []
    configs = {}
    for k in [15, 30, 60]:
        _, ca = cluster(xa, k)
        _, cb = cluster(xb, k)
        for alpha in [0.0, 0.5, 1.0, 1.5]:
            if alpha == 0 and k != 30:
                continue
            for unit in [False, True]:
                name = f'k{k}_alpha{alpha}_unit{int(unit)}'
                za, zb = shift(xa, ca, alpha, unit), shift(xb, cb, alpha, unit)
                score = measure(za, zb, labels_a, labels_b)
                rows.append({'name': name, 'stage': 'centering', 'k': k, 'alpha': alpha, 'unit': unit, 'nca_dim': 0, **score})
                configs[name] = (za, zb)
                print(name, score, flush=True)
        pd.DataFrame(rows).to_csv(OUT / 'sweep.csv', index=False)
    # Rank on training-internal probe neighbors only, never on original validation.
    centering_best = sorted(rows, key=lambda r: (r['neighbor10_macro'], r['accuracy']), reverse=True)[0]
    za, zb = configs[centering_best['name']]
    scale = StandardScaler().fit(za)
    sa, sb = scale.transform(za), scale.transform(zb)
    rows.append({**centering_best, 'name': 'standardized_' + centering_best['name'],
                 'stage': 'scaled', **measure(sa, sb, labels_a, labels_b)})
    for dim in [8, 16, 32]:
        start = time.time()
        nca = NeighborhoodComponentsAnalysis(n_components=dim, init='pca', max_iter=30,
                                             tol=1e-5, random_state=42)
        with warnings.catch_warnings(record=True) as caught:
            nca.fit(sa, labels_a)
        na, nb = nca.transform(sa), nca.transform(sb)
        score = measure(na, nb, labels_a, labels_b)
        row = {**centering_best, 'name': f'nca{dim}', 'stage': 'nca', 'nca_dim': dim,
               'iterations': nca.n_iter_, 'warnings': [str(w.message) for w in caught], **score}
        rows.append(row)
        print(row, f'{time.time()-start:.1f}s', flush=True)
        pd.DataFrame(rows).to_csv(OUT / 'sweep.csv', index=False)
    best = sorted(rows, key=lambda r: (r['neighbor10_macro'], r['accuracy']), reverse=True)[0]
    (OUT / 'selected_config.json').write_text(json.dumps(best, indent=2))
    print('SELECTED', best, flush=True)
    # Refit selected preprocessing on all original training data.
    final_tfidf = clone(tfidf)
    all_x = final_tfidf.fit_transform(frame.text)
    final_svd = TruncatedSVD(n_components=64, random_state=42)
    all_z = final_svd.fit_transform(all_x)
    train_km, centers = cluster(all_z, int(best['k']))
    z = shift(all_z, centers, best['alpha'], best['unit'])
    final_scale = None
    final_nca = None
    if best['stage'] in ['scaled', 'nca']:
        final_scale = StandardScaler().fit(z)
        z = final_scale.transform(z)
    if best['stage'] == 'nca':
        final_nca = NeighborhoodComponentsAnalysis(n_components=int(best['nca_dim']), init='pca',
                                                   max_iter=30, tol=1e-5, random_state=42).fit(z, frame.model)
        z = final_nca.transform(z)
    # This is the first access to original validation text/labels in the search.
    validation = pd.read_csv('artifacts/mlp/validation_split.csv')
    raw_v = final_svd.transform(final_tfidf.transform(validation.text))
    validation_km, vc = cluster(raw_v, int(best['k']))
    zv = shift(raw_v, vc, best['alpha'], best['unit'])
    if final_scale is not None:
        zv = final_scale.transform(zv)
    if final_nca is not None:
        zv = final_nca.transform(zv)
    train_y, valid_y = frame.model.to_numpy(), validation.model.to_numpy()
    final_clf = LogisticRegression(C=1, max_iter=1000, random_state=42).fit(z, train_y)
    prediction = final_clf.predict(zv)
    final = {'selection': best, 'train': neighbor_metrics(z, train_y, z, train_y, True),
             'validation_neighbors_to_train': neighbor_metrics(z, train_y, zv, valid_y),
             'validation_accuracy': accuracy_score(valid_y, prediction),
             'validation_macro_f1': f1_score(valid_y, prediction, average='macro'),
             'train_silhouette': silhouette_score(z, train_y),
             'validation_silhouette': silhouette_score(zv, valid_y)}
    joblib.dump({'tfidf': final_tfidf, 'svd': final_svd, 'train_clusterer': train_km,
                 'scale': final_scale, 'nca': final_nca, 'classifier': final_clf,
                 'config': best}, OUT / 'model.joblib')
    np.save(OUT / 'train_vectors.npy', z)
    np.save(OUT / 'validation_vectors.npy', zv)
    validation.assign(predicted_model=prediction).to_csv(OUT / 'predictions.csv', index=False)
    (OUT / 'metrics.json').write_text(json.dumps(final, indent=2))
    pd.DataFrame(rows).to_csv(OUT / 'sweep.csv', index=False)
    print(json.dumps(final, indent=2), flush=True)


if __name__ == '__main__':
    main()
