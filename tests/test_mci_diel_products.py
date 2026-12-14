import unittest
import numpy as np

from kiri.mci_diel_products import NativeDielMoments, condition_after_pooling


class DielAggregationTests(unittest.TestCase):
    def test_seasonally_unequal_day_share(self):
        s = np.full((12, 2, 1), .5)
        s[:6, 0] = .9; s[:6, 1] = .1
        s[6:, 0] = .1; s[6:, 1] = .9
        f = np.zeros_like(s); f[:6, 0] = 1
        result = condition_after_pooling(f*s, s, np.ones(12))
        self.assertAlmostEqual(result['means'][0, 0], .9)
        self.assertAlmostEqual(result['means'][1, 0], 0)
        self.assertAlmostEqual(result['pooled_all'][0], .45)

    def fixture(self, missing_east=False):
        # Four columns enclosing (0.125 E, 0.125 N); two heights, 0 and 50 m.
        ids = np.array([360*1440, 360*1440+1, 361*1440, 361*1440+1])
        lo = np.full(4, 2); hi = np.full(4, 3)
        share = np.tile(np.array([[.9, .1, .9, .1], [.1, .9, .1, .9]]), (12, 1, 1))
        f = np.tile(np.array([[1, 1, 0, 0, 1, 1, 0, 0], [0, 0, 0, 0, 0, 0, 0, 0]]), (12, 1, 1))
        contribution = f*np.repeat(share, 2, axis=2)
        if missing_east:
            contribution[..., [2, 3, 6, 7]] = np.nan
        return NativeDielMoments(ids, lo, hi, contribution, share)

    def test_spatial_pooling_preserves_joint_quantity(self):
        q = self.fixture().query(np.array([.125]), np.array([.125]), np.array([25.]))
        self.assertAlmostEqual(q['means'][0, 0], .9)
        self.assertAlmostEqual(q['shares'][0, 0], .5)
        self.assertAlmostEqual(q['pooled_all'][0], .45)
        # Interpolating means first would give .5 and loses the joint identity.
        self.assertAlmostEqual(q['interpolate_condition_then_pool'][0, 0], .5)
        np.testing.assert_allclose(np.sum(q['means']*q['shares'], axis=0), q['pooled_all'])

    def test_missing_positive_corner_is_not_renormalized(self):
        q = self.fixture(True).query([.125], [.125], [25.])
        self.assertFalse(q['complete_support'][0])
        self.assertTrue(np.isnan(q['means']).all())

    def test_zero_weight_missing_corner_does_not_contaminate(self):
        q = self.fixture(True).query([0.], [0.], [25.])
        self.assertTrue(q['complete_support'][0])
        self.assertAlmostEqual(q['means'][0, 0], 1)

    def test_zero_stratum_and_missing_positive_month(self):
        s = np.zeros((12, 2, 1)); s[:, 1] = 1
        c = s*.3
        q = condition_after_pooling(c, s)
        self.assertTrue(np.isnan(q['means'][0, 0]))
        self.assertAlmostEqual(q['means'][1, 0], .3)
        c[4, 1] = np.nan
        self.assertTrue(np.isnan(condition_after_pooling(c, s)['means'][1, 0]))

    def test_outside_height_window(self):
        q = self.fixture().query([.125], [.125], [100.])
        self.assertFalse(q['complete_support'][0])

    def test_invalid_moments_rejected(self):
        with self.assertRaises(ValueError):
            condition_after_pooling(np.ones((12, 2, 1)), np.zeros((12, 2, 1)))


if __name__ == '__main__':
    unittest.main()
