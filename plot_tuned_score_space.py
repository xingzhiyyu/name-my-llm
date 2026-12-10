"""Show true GPT IDs in supervised score space, using shared t-SNE coordinates."""
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.manifold import TSNE


def main():
    out = Path('artifacts/full_tfidf_tuning')
    train = pd.read_csv('artifacts/mlp/train_split.csv')
    valid = pd.read_csv('artifacts/mlp/validation_split.csv')
    zt = np.load(out / 'train_score_vectors.npy')
    zv = np.load(out / 'validation_score_vectors.npy')
    coords = TSNE(n_components=2, perplexity=30, metric='cosine', init='pca',
                  learning_rate='auto', random_state=42).fit_transform(np.vstack([zt, zv]))
    combined = pd.concat([train.assign(split='train'), valid.assign(split='validation')], ignore_index=True)
    combined['x'], combined['y'] = coords[:, 0], coords[:, 1]
    combined.to_csv(out / 'score_coordinates.csv', index=False)
    labels = sorted(train.loc[train.model.str.startswith('gpt-'), 'model'].unique())
    fig, axes = plt.subplots(1, 2, figsize=(14, 6), sharex=True, sharey=True)
    palette = plt.get_cmap('tab10')
    for ax, split in zip(axes, ['train', 'validation']):
        subset = combined[combined.split.eq(split)]
        for i, label in enumerate(labels):
            points = subset[subset.model.eq(label)]
            ax.scatter(points.x, points.y, s=22 if split == 'train' else 35,
                       color=palette(i), alpha=.75, label=label)
        ax.set_title(f'{split.title()} GPT samples (true labels)')
        ax.set_xticks([]); ax.set_yticks([])
    axes[1].legend(loc='center left', bbox_to_anchor=(1.01, .5))
    fig.suptitle('Learned supervised class-score space | shared t-SNE coordinates\nModel labels train the projection; validation labels are used only for evaluation/color')
    fig.tight_layout(); fig.savefig(out / 'gpt_train_validation.png', dpi=170); plt.close(fig)
    fig, ax = plt.subplots(figsize=(12, 9))
    for i, label in enumerate(sorted(train.model.unique())):
        points = combined[combined.split.eq('train') & combined.model.eq(label)]
        ax.scatter(points.x, points.y, s=18, alpha=.7, color=plt.get_cmap('tab20')(i), label=label)
    ax.set_title('Training samples | true model IDs | supervised class-score space')
    ax.set_xticks([]); ax.set_yticks([])
    ax.legend(loc='center left', bbox_to_anchor=(1.01, .5), fontsize=9)
    fig.tight_layout(); fig.savefig(out / 'train_all_models.png', dpi=170); plt.close(fig)


if __name__ == '__main__':
    main()
