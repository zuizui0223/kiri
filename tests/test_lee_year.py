"""Check shared terrain support, the fixed-year comparison and endpoint selection."""
import unittest

import numpy as np

from scripts.lee_common_air import P0, T0, humidity
from scripts.lee_year import endpoint
from scripts.lee_year_stats import compare


class LeeYearTest(unittest.TestCase):
    def setUp(self):
        self.x = np.zeros((2, 8, 4))
        self.x[:, 4] = [[10, 20, 10, 0], [20, 10, 5, 5]]
        self.x[:, 5] = [[2, 8, 10, 0], [10, 1, 0, 5]]
        self.counts = np.array([[5, 5, 4, 5], [5, 5, 5, 5]])

    def test_shared_classes(self):
        # A sparse class and a class with no Yakushima endpoint receive no weight.
        result, mass = compare(self.x, self.counts)
        np.testing.assert_allclose(mass, [.25, .25, 0, 0])
        self.assertEqual(result['strata'], 2)
        self.assertEqual(result['sado_higher'], 1)
        self.assertAlmostEqual(result['ref_yaku_pct'], 30.)
        self.assertAlmostEqual(result['ref_sado_pct'], 30.)
        self.assertAlmostEqual(result['ref_delta_pp'], 0.)

    def test_fixed_and_missing_support(self):
        fixed = np.array([.15, .05, 0., 0.])
        result, _ = compare(self.x, self.counts, fixed=fixed)
        self.assertAlmostEqual(result['ref_yaku_pct'], 25.)
        self.assertAlmostEqual(result['ref_sado_pct'], 40.)
        self.assertAlmostEqual(result['ref_delta_pp'], 15.)
        self.assertIsNone(compare(self.x, self.counts, minimum=6)[0])

    def test_endpoint_brackets_dry_saturation(self):
        for height in (100., 300., 500.):
            reached = endpoint(T0, P0, humidity(height), height + np.array([-.01, .01]))
            np.testing.assert_array_equal(reached, [False, True])


if __name__ == '__main__':
    unittest.main()
