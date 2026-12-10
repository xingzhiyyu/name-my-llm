"""Per-model false-positive sources and false-negative destinations."""
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np
import pandas as pd


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', default='artifacts/full_tfidf_tuning')
    root = Path(parser.parse_args().root)
    out = root / 'errors'
    out.mkdir(parents=True, exist_ok=True)
    predictions = pd.read_csv(root / 'predictions.csv')
    coordinates = pd.read_csv(root / 'score_coordinates.csv')
    coordinates = coordinates[coordinates.split.eq('validation')].set_index('id')
    data = predictions.join(coordinates[['x', 'y']], on='id')
    assert len(data) == 540 and data[['x', 'y']].notna().all().all()
    rows = []
    for target in sorted(data.model.unique()):
        actual = data.model.eq(target)
        predicted = data.predicted_model.eq(target)
        tp, fp, fn = actual & predicted, ~actual & predicted, actual & ~predicted
        incoming = data.loc[fp, 'model'].value_counts()
        outgoing = data.loc[fn, 'predicted_model'].value_counts()
        summary = {'model': target, 'correct': int(tp.sum()), 'false_positive': int(fp.sum()),
                   'false_negative': int(fn.sum()), 'predicted_count': int(predicted.sum()),
                   'precision': float(tp.sum()/max(predicted.sum(), 1)), 'recall': float(tp.sum()/actual.sum())}
        rows.append(summary)
        data.loc[fp].to_csv(out / f'{target}_incoming.csv', index=False)
        data.loc[fn].to_csv(out / f'{target}_outgoing.csv', index=False)
        pd.DataFrame({'true_source': incoming.index, 'count': incoming.values}).to_csv(out / f'{target}_incoming_counts.csv', index=False)
        pd.DataFrame({'predicted_destination': outgoing.index, 'count': outgoing.values}).to_csv(out / f'{target}_outgoing_counts.csv', index=False)
        height = max(5, max(len(incoming), len(outgoing)) * .38 + 1.8)
        fig, ax = plt.subplots(figsize=(12, height))
        ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis('off')
        ax.text(.01, .97, f'FALSE POSITIVES ({fp.sum()})\nTrue source -> predicted {target}', ha='left', va='top', fontsize=11, color='#b66900')
        ax.text(.70, .97, f'FALSE NEGATIVES ({fn.sum()})\nTrue {target} -> predicted destination', ha='left', va='top', fontsize=11, color='#b32727')
        box = FancyBboxPatch((.35, .40), .30, .20, boxstyle='round,pad=0.015', facecolor='#f0f3f5', edgecolor='#444')
        ax.add_patch(box)
        ax.text(.5, .5, f'{target}\nCorrect: {tp.sum()}/30\nFP: {fp.sum()} | FN: {fn.sum()}', ha='center', va='center', fontsize=12)
        for series, left, color in [(incoming, True, '#b66900'), (outgoing, False, '#b32727')]:
            locations = np.linspace(.82, .15, len(series)) if len(series) > 1 else [.5]
            for (label, count), y in zip(series.items(), locations):
                ax.text(.01 if left else .73, y, f'{label}: {count}', va='center', ha='left', fontsize=11)
                xy, xytext = ((.335, .5), (.275, y)) if left else ((.715, y), (.665, .5))
                ax.annotate('', xy=xy, xytext=xytext,
                            arrowprops={'arrowstyle': '->', 'color': color, 'lw': .8 + .3*int(count),
                                        'connectionstyle': 'arc3,rad=0.05'})
        if incoming.empty:
            ax.text(.05, .5, 'None', fontsize=12)
        if outgoing.empty:
            ax.text(.78, .5, 'None', fontsize=12)
        fig.suptitle('Validation error flow | all 18 classes compete', fontsize=14)
        fig.tight_layout(); fig.savefig(out / f'{target}_flow.png', dpi=160); plt.close(fig)
        fig, ax = plt.subplots(figsize=(10, 7))
        ax.scatter(data.x, data.y, s=15, color='#bbbbbb', alpha=.25, label='Other samples')
        for mask, color, label, marker in [(tp, '#238443', f'Correct target: {tp.sum()}', 'o'),
                                            (fp, '#de8f05', f'Other -> target (FP): {fp.sum()}', '^'),
                                            (fn, '#c92f2f', f'Target -> other (FN): {fn.sum()}', 'x')]:
            ax.scatter(data.loc[mask, 'x'], data.loc[mask, 'y'], s=65, color=color,
                       marker=marker, alpha=.85, label=label)
        ax.set_title(f'{target} | validation predictions\nShared supervised-score t-SNE coordinates')
        ax.set_xticks([]); ax.set_yticks([]); ax.legend(loc='best', fontsize=10)
        fig.tight_layout(); fig.savefig(out / f'{target}_scatter.png', dpi=160); plt.close(fig)
        assert int(tp.sum() + fn.sum()) == 30
    result = pd.DataFrame(rows)
    result.to_csv(out / 'summary.csv', index=False)
    result.to_json(out / 'summary.json', orient='records', indent=2)
    assert result.false_positive.sum() == result.false_negative.sum() == 540 - result.correct.sum()
    print(result.to_string(index=False))
    print('Verified per-class totals and matching FP/FN totals.')


if __name__ == '__main__':
    main()
