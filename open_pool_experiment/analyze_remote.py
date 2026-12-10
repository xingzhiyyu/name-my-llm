"""Remote inference, paired uncertainty, sample geometry and artifact packaging."""
import importlib.metadata
import json
from pathlib import Path
import shutil

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.manifold import TSNE
from sklearn.neighbors import NearestNeighbors

from gpu_linear import ROOT, Store, predict


def embed(scores):
    centered = scores - scores.mean(1, keepdims=True)
    return centered / np.maximum(np.linalg.norm(centered, axis=1, keepdims=True), 1e-12)


def neighbors(reference, labels, query, targets, self_query=False):
    ids = NearestNeighbors(n_neighbors=11 if self_query else 10, metric='cosine').fit(reference).kneighbors(query, return_distance=False)
    if self_query:
        ids = np.array([[j for j in row if j != i][:10] for i, row in enumerate(ids)])
    per_row = (labels[ids] == targets[:, None]).mean(1)
    return {'macro_same_model_at10': float(np.mean([per_row[targets == label].mean() for label in np.unique(targets)])),
            'gpt_same_model_at10': float(per_row[np.char.startswith(targets.astype(str), 'gpt-')].mean())}


def main():
    torch.set_num_threads(4)
    folder = ROOT/'results'
    winner = json.loads((folder/'predeclared_winner.json').read_text())['name']
    selection = json.loads((folder/'selected_configs.json').read_text())
    out = folder/'analysis'
    out.mkdir(exist_ok=True)
    store = Store('final')
    config = selection[winner]
    saved = np.load(folder/winner/'weights.npz')
    w = torch.as_tensor(saved['w'], device='cuda')
    bias = torch.as_tensor(saved['bias'], device='cuda')
    centers = store.expanded_centers()
    official = pd.read_csv(store.root/'official.csv')
    official['origin'] = 'official'
    pool = pd.read_parquet(ROOT/'data'/'clean_pool.parquet', columns=['id', 'text', 'model', 'source_dataset'])
    sampled = pool.groupby('model', group_keys=False).sample(n=100, random_state=42).copy()
    del pool
    sampled['origin'] = 'open_pool_sample'
    sample = pd.concat([official, sampled], ignore_index=True)
    tfidf = joblib.load(store.root/'tfidf.joblib')
    sample_x = tfidf.transform(sample.text).tocsr()
    train_scores = embed(predict(sample_x, w, bias, centers, config['alpha']))
    validation_scores = embed(np.load(folder/winner/'validation_logits.npy'))
    valid = pd.read_csv(folder/winner/'predictions.csv')
    np.save(out/'train_sample_vectors.npy', train_scores)
    np.save(out/'validation_vectors.npy', validation_scores)
    sample.assign(split='train').to_csv(out/'train_sample.csv', index=False)
    valid.to_csv(out/'predictions.csv', index=False)
    scores = np.vstack([train_scores, validation_scores])
    coordinates = TSNE(n_components=2, perplexity=30, metric='cosine', init='pca',
                       learning_rate='auto', random_state=42).fit_transform(scores)
    combined = pd.concat([sample.assign(split='train'), valid.assign(split='validation', origin='official_holdout')], ignore_index=True)
    combined['x'], combined['y'] = coordinates[:, 0], coordinates[:, 1]
    combined.to_csv(out/'score_coordinates.csv', index=False)
    yt, yv = sample.model.to_numpy(), valid.model.to_numpy()
    geometry = {'winner_selected_on_development': winner,
                'plot_train_rows': len(sample), 'plot_pool_rows': len(sampled),
                'plot_official_rows': len(official), 'validation_rows': len(valid),
                'train_sample_neighbors': neighbors(train_scores, yt, train_scores, yt, True),
                'validation_to_train_sample': neighbors(train_scores, yt, validation_scores, yv),
                'validation_to_official_train': neighbors(train_scores[:len(official)], yt[:len(official)], validation_scores, yv),
                'representation': 'supervised class scores, row-mean centered and L2 normalized',
                'plot': 'one shared t-SNE, random seed42; all540 validation rows; train includes all2159 official plus100/class pool'}
    (out/'geometry.json').write_text(json.dumps(geometry, indent=2))
    rng = np.random.default_rng(42)
    prompts = sorted(valid.prompt_id.unique())
    contrasts = {}
    for before, after in [('official_plain', 'augmented_plain'), ('official_centered', 'augmented_centered'),
                          ('augmented_plain', 'augmented_centered')]:
        a, b = pd.read_csv(folder/before/'predictions.csv'), pd.read_csv(folder/after/'predictions.csv')
        assert a.id.tolist() == b.id.tolist() == valid.id.tolist()
        delta = b.predicted_model.eq(b.model).astype(int) - a.predicted_model.eq(a.model).astype(int)
        per_prompt = np.array([delta[valid.prompt_id.eq(p)].mean() for p in prompts])
        bootstrap = per_prompt[rng.integers(0, len(prompts), size=(5000, len(prompts)))].mean(1)
        contrasts[f'{after}_minus_{before}'] = {'accuracy_difference': float(delta.mean()),
                                              'correct_difference': int(delta.sum()),
                                              'prompt_bootstrap_95_ci': np.quantile(bootstrap, [.025,.975]).tolist()}
    historical_path = ROOT/'historical_predictions.csv'
    if historical_path.exists():
        old = pd.read_csv(historical_path).set_index('id').loc[valid.id]
        assert old.model.tolist() == valid.model.tolist()
        old_correct = old.predicted_model.eq(old.model).to_numpy().astype(int)
        new_correct = valid.predicted_model.eq(valid.model).to_numpy().astype(int)
        assert int(old_correct.sum()) == 208
        delta = new_correct - old_correct
        per_prompt = np.array([delta[valid.prompt_id.eq(p).to_numpy()].mean() for p in prompts])
        bootstrap = per_prompt[rng.integers(0, len(prompts), size=(5000, len(prompts)))].mean(1)
        contrasts['selected_augmented_minus_historical_38.52'] = {
            'historical_accuracy': float(old_correct.mean()), 'accuracy_difference': float(delta.mean()),
            'correct_difference': int(delta.sum()),
            'prompt_bootstrap_95_ci': np.quantile(bootstrap, [.025,.975]).tolist()}
    (out/'paired_comparisons.json').write_text(json.dumps(contrasts, indent=2))
    environment = {'host': __import__('platform').node(), 'gpu': torch.cuda.get_device_name(0),
                   'python': __import__('sys').executable,
                   'packages': {name: importlib.metadata.version(name) for name in ['numpy','pandas','scipy','scikit-learn','torch','pyarrow']}}
    (folder/'environment.json').write_text(json.dumps(environment, indent=2))
    shutil.copy(ROOT/'audit.json', folder/'audit.json')
    shutil.copy(ROOT/'download_manifest.json', folder/'download_manifest.json')
    for name in ['classification_report.csv', 'confusion.csv', 'metrics.json']:
        shutil.copy(folder/winner/name, out/name)
    # Include the frozen representation and centroids with the reviewable artifacts.
    model_folder = folder/'preprocessing'
    model_folder.mkdir(exist_ok=True)
    for name in ['tfidf.joblib','official_centers.npy','expanded_centers.npy','probe_centers.npy']:
        shutil.copy(store.root/name, model_folder/name)
    print(json.dumps(geometry, indent=2), flush=True)
    print(json.dumps(contrasts, indent=2), flush=True)
    print('ANALYSIS COMPLETE', flush=True)


if __name__ == '__main__':
    main()
