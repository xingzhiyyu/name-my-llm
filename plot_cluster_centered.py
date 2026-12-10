"""Plots only: prompt IDs select one topic; never used in model preprocessing."""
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
from sklearn.metrics import adjusted_rand_score
from sklearn.preprocessing import normalize

from train_cluster_centered import subtract_centers


def main():
    out = Path('artifacts/cluster_centered')
    saved = joblib.load(out / 'preprocessing.joblib')
    valid = pd.read_csv(out / 'independent_validation_clusters.csv')
    train = pd.read_csv('artifacts/mlp/train_split.csv')
    x_train = saved['tfidf'].transform(train.text)
    x_valid = saved['tfidf'].transform(valid.text)
    centers = saved['clusterer'].cluster_centers_
    centered_train = subtract_centers(x_train, centers, saved['clusterer'].predict(x_train))
    centered_valid = subtract_centers(x_valid, saved['validation_clusterer'].cluster_centers_, valid.cluster.to_numpy())
    svd = TruncatedSVD(n_components=50, random_state=42).fit(centered_train)
    coordinates = TSNE(n_components=2, perplexity=30, metric='cosine', init='pca',
                       learning_rate='auto', random_state=42).fit_transform(normalize(svd.transform(centered_valid)))
    valid.assign(x=coordinates[:, 0], y=coordinates[:, 1]).to_csv(out / 'centered_coordinates.csv', index=False)
    raw = pd.read_csv('artifacts/linear/clustering/coordinates.csv').set_index('id').loc[valid.id]
    raw_coordinates = raw[['tsne_x', 'tsne_y']].to_numpy()
    # Prompt ID is used for this selection and plot labels only.
    prompt = sorted(valid.prompt_id.unique())[0]
    mask = valid.prompt_id.eq(prompt).to_numpy()
    subset = valid[mask].copy()
    subset.to_csv(out / 'one_prompt_samples.csv', index=False)
    (out / 'plot_metadata.json').write_text(json.dumps({
        'prompt': prompt, 'samples': int(mask.sum()),
        'assigned_clusters': subset.cluster.value_counts().sort_index().to_dict(),
        'validation_cluster_topic_ARI_evaluation_only': adjusted_rand_score(valid.prompt_id, valid.cluster),
        'note': 'Prompt IDs only select highlighted points. Before/after t-SNE layouts are fitted independently.'}, indent=2))
    fig, ax = plt.subplots(figsize=(11, 8))
    points = ax.scatter(raw_coordinates[:, 0], raw_coordinates[:, 1], c=valid.cluster,
                        cmap='turbo', vmin=-0.5, vmax=29.5, s=25, alpha=0.75)
    ax.scatter(raw_coordinates[mask, 0], raw_coordinates[mask, 1], s=120,
               facecolors='none', edgecolors='black', linewidths=1.5)
    ax.set_title(f'Validation TF-IDF space | independent K-Means: 30 clusters\nBlack rings: one topic ({prompt}, 18 model answers)')
    ax.set_xticks([]); ax.set_yticks([])
    fig.colorbar(points, ax=ax, label='K-Means cluster ID')
    fig.tight_layout(); fig.savefig(out / 'clusters_one_prompt.png', dpi=160); plt.close(fig)
    fig, axes = plt.subplots(2, 1, figsize=(12, 11))
    labels = sorted(subset.model.unique())
    palette = plt.get_cmap('tab20')
    for ax, coords, title in zip(axes, [raw_coordinates, coordinates],
                                ['Before subtracting cluster centroids', 'After subtracting cluster centroids']):
        for i, label in enumerate(labels):
            index = np.flatnonzero(mask & valid.model.eq(label).to_numpy())[0]
            ax.scatter(coords[index, 0], coords[index, 1], color=palette(i), s=70, label=f'{i+1}: {label}')
            ax.annotate(str(i+1), coords[index], xytext=(5, 5), textcoords='offset points', fontsize=8)
        ax.set_title(f'{title} | topic {prompt}')
        ax.set_xticks([]); ax.set_yticks([])
        ax.margins(0.15)
    axes[0].legend(loc='center left', bbox_to_anchor=(1.01, 0.5), fontsize=9)
    fig.suptitle('One topic: 18 answers, colored by true model\nIndependent t-SNE layouts; axes/distances are not comparable between panels')
    fig.tight_layout(); fig.savefig(out / 'one_prompt_before_after.png', dpi=160); plt.close(fig)
    print((out / 'plot_metadata.json').read_text())


if __name__ == '__main__':
    main()
