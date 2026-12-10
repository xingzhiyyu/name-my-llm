"""Render saved embedding experiment confusion matrices and a summary."""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd


def main():
    root = Path('artifacts/embeddings')
    rows = []
    for metrics_path in sorted(root.glob('*/metrics.json')):
        model = metrics_path.parent.name
        for variant, metrics in json.loads(metrics_path.read_text()).items():
            rows.append({'model': model, 'features': variant, **metrics})
            matrix = pd.read_csv(metrics_path.parent / f'{variant}_confusion.csv', index_col=0)
            fig, ax = plt.subplots(figsize=(14, 12))
            image = ax.imshow(matrix.values, cmap='Blues', vmin=0, vmax=30)
            ax.set_xticks(range(len(matrix)), matrix.columns, rotation=65, ha='right', fontsize=9)
            ax.set_yticks(range(len(matrix)), matrix.index, fontsize=9)
            ax.set_xlabel('Predicted model')
            ax.set_ylabel('True model')
            ax.set_title(f'{model} | {variant} | accuracy {metrics["accuracy"]:.2%}')
            for i in range(len(matrix)):
                for j in range(len(matrix)):
                    value = int(matrix.iloc[i, j])
                    ax.text(j, i, str(value), ha='center', va='center', fontsize=8,
                            color='white' if value > 15 else 'black')
            fig.colorbar(image, ax=ax, label='Examples')
            fig.tight_layout()
            fig.savefig(metrics_path.parent / f'{variant}_confusion.png', dpi=180)
            plt.close(fig)
    if rows:
        pd.DataFrame(rows).to_csv(root / 'comparison.csv', index=False)
        print(pd.DataFrame(rows)[['model', 'features', 'accuracy', 'macro_f1']].to_string(index=False))


if __name__ == '__main__':
    main()
