"""Explicit style features, preserving original Unicode punctuation."""
import re

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin


class PunctuationFeatures(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None):
        return self

    def get_feature_names_out(self, input_features=None):
        names = ['curly_apostrophe', 'curly_double_quote', 'em_dash',
                 'spaced_em_dash', 'spaced_en_dash', 'spaced_hyphen',
                 'semicolon', 'straight_apostrophe', 'straight_quote',
                 'colon', 'newline']
        return np.array([f'{n}_{suffix}' for n in names
                         for suffix in ['present', 'per_1000_chars']] + ['log_length'])

    def transform(self, X):
        rows = []
        for text in X:
            counts = [text.count('’') + text.count('‘'),
                      text.count('“') + text.count('”'), text.count('—'),
                      len(re.findall(r'\s—\s', text)),
                      len(re.findall(r'\s–\s', text)),
                      len(re.findall(r'\s-\s', text)), text.count(';'),
                      text.count("'"), text.count('"'), text.count(':'),
                      text.count('\n')]
            rows.append([v for c in counts for v in
                         [float(c > 0), c * 1000 / max(len(text), 1)]]
                        + [np.log1p(len(text))])
        return np.asarray(rows, dtype=np.float32)
