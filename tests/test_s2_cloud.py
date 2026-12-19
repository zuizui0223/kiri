import unittest
import numpy as np
from scripts import s2_cloud as s


class TestCounts(unittest.TestCase):
    def test_classes_and_parity(self):
        c = s.Counts((2, 3))
        scl = np.array([[0, 1, 8], [9, 10, 4]], np.uint8)
        c.add(scl, 6, 2021)
        self.assertEqual(c.valid[5].tolist(), [[0, 0, 1], [1, 1, 1]])
        self.assertEqual(c.cloud[5].tolist(), [[0, 0, 1], [1, 0, 0]])
        self.assertEqual(int(c.valid_par[1].sum()), 4); self.assertEqual(int(c.valid_par[0].sum()), 0)
        self.assertEqual(int(c.cirrus.sum()), 1)
        f = s.freq(c.cloud.sum(0), c.valid.sum(0))
        self.assertTrue(np.isnan(f[0, 0])); self.assertEqual(f[0, 2], 1.0); self.assertEqual(f[1, 1], 0.0)

    def test_block(self):
        a = np.ones((2, 6, 6), np.uint16)
        self.assertEqual(s.block(a).shape, (2, 2, 2)); self.assertEqual(int(s.block(a)[0, 0, 0]), 9)


if __name__ == "__main__":
    unittest.main()
