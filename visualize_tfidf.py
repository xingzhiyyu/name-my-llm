"""Visualize validation TF-IDF geometry and Gemini probability Top 28 composition."""
import json
from pathlib import Path

import joblib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import TruncatedSVD
from sklearn.manifold import TSNE
from sklearn.metrics import silhouette_score
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import normalize


def main():
    out = Path('artifacts/linear/clustering')
    out.mkdir(parents=True, exist_ok=True)
    model = joblib.load('artifacts/linear/word_char_logistic.joblib')
    valid = pd.read_csv('artifacts/mlp/validation_split.csv')
    features = normalize(model['tfidf'].transform(valid.text))
    family = valid.model.str.split('-').str[0]
    metrics = {f'{name}_silhouette': silhouette_score(features, labels, metric='cosine')
               for name, labels in [('model', valid.model), ('family', family), ('prompt', valid.prompt_id)]}
    neighbors = NearestNeighbors(n_neighbors=6, metric='cosine').fit(features).kneighbors(return_distance=False)
    # Explicitly remove self, which may or may not be returned by the query API.
    neighbors = np.asarray([[j for j in row if j != i][:5] for i, row in enumerate(neighbors)])
    for name, labels in [('model', valid.model.to_numpy()), ('family', family.to_numpy()),
                         ('prompt', valid.prompt_id.to_numpy())]:
        metrics[f'top5_neighbor_same_{name}'] = float((labels[neighbors] == labels[:, None]).mean())
    train = pd.read_csv('artifacts/mlp/train_split.csv')
    svd = TruncatedSVD(n_components=50, random_state=42)
    svd.fit(normalize(model['tfidf'].transform(train.text)))
    reduced = normalize(svd.transform(features))
    coords = TSNE(n_components=2, perplexity=30, metric='cosine', init='pca',
                  learning_rate='auto', random_state=42).fit_transform(reduced)
    selection = pd.read_csv('artifacts/linear/gemini36_probability_top28/selected_top28.csv')
    selected = valid.id.isin(selection.id).to_numpy()
    fig, ax = plt.subplots(figsize=(12, 9))
    classes = sorted(valid.model.unique())
    colors = plt.get_cmap('tab20')
    for i, label in enumerate(classes):
        mask = valid.model.eq(label).to_numpy()
        ax.scatter(coords[mask, 0], coords[mask, 1], s=32, color=colors(i), alpha=0.8, label=label)
    ax.scatter(coords[selected, 0], coords[selected, 1], s=115, facecolors='none',
               edgecolors='black', linewidths=1.2, label='Gemini 3.6 probability Top 28')
    ax.set_title('Validation TF-IDF: SVD(50) + t-SNE\nColor = true model; black ring = selected Top 28')
    ax.set_xticks([])
    ax.set_yticks([])
    ax.legend(loc='center left', bbox_to_anchor=(1.01, 0.5), fontsize=9)
    fig.tight_layout()
    fig.savefig(out / 'tfidf_tsne.png', dpi=160)
    plt.close(fig)
    counts = selection.model.value_counts()
    counts.to_csv(out / 'top28_true_labels.csv')
    fig, ax = plt.subplots(figsize=(9, 5))
    bars = ax.barh(counts.index[::-1], counts.values[::-1])
    ax.bar_label(bars, padding=3)
    ax.set_xlim(0, max(counts.values) + 2)
    ax.set_xlabel('Examples')
    ax.set_title('Gemini 3.6 probability Top 28: true labels')
    fig.tight_layout()
    fig.savefig(out / 'top28_composition.png', dpi=160)
    plt.close(fig)
    valid.assign(tsne_x=coords[:, 0], tsne_y=coords[:, 1], selected_top28=selected).to_csv(out / 'coordinates.csv', index=False)
    (out / 'metrics.json').write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics, indent=2))
    print(counts.to_string())


if __name__ == '__main__':
    main()
