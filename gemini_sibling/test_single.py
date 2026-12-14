import unittest
import numpy as np
from .eval_single import OUT, data, splits, raw_base
from .single_text import Detector, FLASH, three_way, pair_scores


class SingleTextTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = Detector(OUT)
        _, cls.valid = splits()

    def test_export_parity(self):
        x = self.model.margins(self.valid.text.tolist())
        np.testing.assert_allclose(x, data(self.valid.id)[0], atol=2e-6)

    def test_independent(self):
        texts = self.valid.loc[self.valid.model.isin(FLASH), "text"].tolist()
        single = np.array([list(self.model.predict(t).values()) for t in texts])
        batch = three_way(pair_scores(self.model.margins(texts[::-1]), self.model.head))[::-1]
        np.testing.assert_allclose(batch, single, atol=1e-7)
        with self.assertRaises(ValueError):
            self.model.predict("  ")

    def test_gate(self):
        classes, p = raw_base(self.valid.id)
        original = p.copy()
        q = self.model.rerank(self.valid.text.tolist(), p, classes)
        np.testing.assert_array_equal(original, p)
        np.testing.assert_allclose(q.sum(1), 1)
        cols = [classes.index(m) for m in FLASH]
        outside = [j for j in range(len(classes)) if j not in cols]
        np.testing.assert_array_equal(p[:, outside], q[:, outside])
        np.testing.assert_allclose(p[:, cols].sum(1), q[:, cols].sum(1))
        gate = np.isin(np.argsort(-p)[:, :2], cols).all(1)
        np.testing.assert_array_equal(q[~gate], p[~gate])
        y = np.array([classes.index(m) for m in self.valid.model])
        self.assertEqual(int((q.argmax(1) == y).sum()), 343)


if __name__ == "__main__":
    unittest.main()
