"""Validation-only quota: retain the 28 strongest Gemini 3.6 probability margins."""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score


def main():
    target = 'gemini-3.6-flash'
    out = Path('artifacts/linear/gemini36_top28')
    out.mkdir(parents=True, exist_ok=True)
    model = joblib.load('artifacts/linear/word_char_logistic.joblib')
    valid = pd.read_csv('artifacts/mlp/validation_split.csv')
    probabilities = model.predict_proba(valid.text)
    classes = model.classes_
    target_index = list(classes).index(target)
    alternatives = probabilities.copy()
    alternatives[:, target_index] = -np.inf
    alternative_indices = alternatives.argmax(axis=1)
    alternative_probability = alternatives.max(axis=1)
    margin = probabilities[:, target_index] - alternative_probability
    # Labels are used only for evaluation below, never for selecting the quota.
    selected = np.zeros(len(valid), dtype=bool)
    selected[np.argsort(-margin, kind='stable')[:28]] = True
    original = classes[probabilities.argmax(axis=1)]
    adjusted = classes[alternative_indices].copy()
    adjusted[selected] = target
    predictions = valid.assign(
        original_prediction=original,
        gemini_probability=probabilities[:, target_index],
        alternative_model=classes[alternative_indices],
        alternative_probability=alternative_probability,
        margin=margin, selected_for_gemini=selected,
        predicted_model=adjusted,
    )
    assert sum(adjusted == target) == 28
    assert margin[selected].min() >= margin[~selected].max()
    predictions.to_csv(out / 'predictions.csv', index=False)
    predictions[selected].sort_values('margin', ascending=False).to_csv(out / 'selected_top28.csv', index=False)
    predictions[adjusted != original].sort_values('margin', ascending=False).to_csv(out / 'changed_predictions.csv', index=False)
    metrics = {'target': target, 'quota': 28,
               'ranking': 'P(target) - max P(other classes)',
               'minimum_selected_margin': float(margin[selected].min())}
    for name, pred in [('before', original), ('after', adjusted)]:
        report = classification_report(valid.model, pred, output_dict=True, zero_division=0)
        metrics[name] = {'accuracy': accuracy_score(valid.model, pred),
                         'macro_f1': f1_score(valid.model, pred, average='macro'),
                         'correct': int(sum(pred == valid.model)),
                         'target_predictions': int(sum(pred == target)),
                         'target_correct': int(sum((pred == target) & (valid.model == target))),
                         'target_report': report[target]}
        pd.DataFrame(report).T.to_csv(out / f'{name}_report.csv')
    metrics['changed'] = int(sum(adjusted != original))
    metrics['fixed'] = int(sum((original != valid.model) & (adjusted == valid.model)))
    metrics['broken'] = int(sum((original == valid.model) & (adjusted != valid.model)))
    pd.DataFrame(confusion_matrix(valid.model, adjusted, labels=classes), index=classes,
                 columns=classes).to_csv(out / 'confusion.csv')
    (out / 'metrics.json').write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics, indent=2))


if __name__ == '__main__':
    main()
