"""Render downloaded coordinates/results only; all model computation is remote."""
import argparse
from pathlib import Path
import subprocess
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--results', default='artifacts/open_pool_remote/results')
    args = parser.parse_args()
    root = Path(args.results)
    analysis = root/'analysis'
    d = pd.read_csv(analysis/'score_coordinates.csv')
    d['family'] = d.model.str.split('-').str[0]
    for family in sorted(d.family.unique()):
        labels = sorted(d.loc[d.family.eq(family), 'model'].unique())
        fig, axes = plt.subplots(1, 2, figsize=(14, 6), sharex=True, sharey=True)
        for ax, split in zip(axes, ['train', 'validation']):
            for i, label in enumerate(labels):
                s = d[d.split.eq(split)&d.model.eq(label)]
                ax.scatter(s.x, s.y, s=19 if split == 'train' else 35,
                           color=plt.get_cmap('tab10')(i), alpha=.7, label=f'{label} (n={len(s)})')
            ax.set_title(f'{split.title()} | {family}')
            ax.set_xticks([]); ax.set_yticks([])
        axes[1].legend(loc='center left', bbox_to_anchor=(1.01,.5), fontsize=10)
        fig.suptitle('Open Pool augmentation | learned score space | shared t-SNE\nTraining plot: all 2,159 official + 100/class pool sample; validation: unchanged 540')
        fig.tight_layout(); fig.savefig(analysis/f'{family}_train_validation.png', dpi=170); plt.close(fig)
        for split in ['train', 'validation']:
            fig, ax = plt.subplots(figsize=(8, 7))
            for i, label in enumerate(labels):
                s = d[d.split.eq(split)&d.model.eq(label)]
                ax.scatter(s.x, s.y, s=22 if split == 'train' else 45,
                           color=plt.get_cmap('tab10')(i), alpha=.75, label=label)
            ax.set_title(f'{family} | {split} | Open Pool augmented', fontsize=14)
            ax.set_xticks([]); ax.set_yticks([])
            ax.legend(loc='upper center', bbox_to_anchor=(.5,-.02), ncol=2, fontsize=11)
            fig.tight_layout(); fig.savefig(analysis/f'{family}_{split}.png', dpi=170); plt.close(fig)
    confusion = pd.read_csv(analysis/'confusion.csv', index_col=0)
    fig, ax = plt.subplots(figsize=(14, 12))
    image = ax.imshow(confusion.values, cmap='Blues', vmin=0, vmax=30)
    ax.set_xticks(range(18), confusion.columns, rotation=65, ha='right', fontsize=9)
    ax.set_yticks(range(18), confusion.index, fontsize=9)
    ax.set_xlabel('Predicted model'); ax.set_ylabel('True model')
    ax.set_title('Open Pool augmented model | unchanged 540-row official holdout')
    for i in range(18):
        for j in range(18):
            v = int(confusion.iloc[i,j])
            ax.text(j,i,str(v),ha='center',va='center',fontsize=8,color='white' if v>15 else 'black')
    fig.colorbar(image, ax=ax, label='Examples');fig.tight_layout()
    fig.savefig(analysis/'confusion.png', dpi=170);plt.close(fig)
    subprocess.run([sys.executable, 'plot_error_flows.py', '--root', str(analysis)], check=True)
    print('Rendered family plots, confusion matrix and all18 error-flow/scatter pairs.')


if __name__ == '__main__':
    main()
