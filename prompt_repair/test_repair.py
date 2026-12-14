import unittest
import numpy as np
from .repair import repair
from gemini_sibling.peer_style import PAIR, adjust, features


class RepairTest(unittest.TestCase):
    def test_rescue_and_isolation(self):
        texts = ["solar flare proton magnet plasma"] * 5 + ["ocean reef squid coral"] * 5 + ["noise"]
        result = repair(texts, [[0, 1], [6, 7]], guarded=False)
        self.assertEqual([list(g) for g in result], [list(range(5)), list(range(5, 10))])

    def test_guarded_repair(self):
        texts = ["solar flare proton magnet plasma"] * 18 + ["ocean reef squid coral"] * 18
        full = list(range(18))
        seed = list(range(18, 32))
        self.assertEqual([list(g) for g in repair(texts, [full, seed])],
                         [full, list(range(18, 36))])
        sparse = [list(range(7)), list(range(7, 14))]
        self.assertEqual([list(g) for g in repair(texts, sparse)], sparse)
        separate = [full, list(range(18, 27)), list(range(27, 36))]
        result = repair(texts + ["new topic"] * 18, separate + [list(range(36, 54))])
        self.assertEqual([list(g) for g in result], separate + [list(range(36, 54))])

    def test_no_witness(self):
        self.assertEqual(repair(["alpha beta", "alpha beta", "noise"], [], guarded=False), [])
        self.assertEqual(repair(["", "the", "a"], [], guarded=False), [])
        self.assertEqual(repair(["ab", "cd", "ef"], [], guarded=False), [])

    def test_validation(self):
        with self.assertRaises(ValueError):
            repair([""] * 3, [[0, 1], [1, 2]])
        with self.assertRaises(ValueError):
            repair([""] * 19, [list(range(19))])
        out = repair(["alpha beta gamma"] * 23, [list(range(18))])
        self.assertEqual(list(out[0]), list(range(18)))
        self.assertTrue(all(len(g) <= 18 for g in out))
        self.assertEqual(len(set(np.concatenate(out))), sum(map(len, out)))

    def test_style_guard(self):
        p = np.array([[.4, .5, .1], [.2, .1, .7]])
        q = adjust(p, [*PAIR, "other"], [1., 1.])
        np.testing.assert_allclose(q.sum(1), 1)
        np.testing.assert_array_equal(q[1], p[1])
        self.assertGreater(q[0, 0], p[0, 0])
        self.assertTrue(np.isfinite(features(["the", "", "a"])).all())


if __name__ == "__main__":
    unittest.main()
