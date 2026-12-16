"""Pair construction, invariants, selected controls and directional denominators."""
import unittest
import numpy as np

from scripts.lee_order import choose, drop, effects, simulate


def path(right=102.):
    return np.interp(np.arange(51), [0,6,16,34,44,50], [0,102,205,10,right,230])


class OrderTest(unittest.TestCase):
    def test_geometry(self):
        z = np.stack([path(102.8), np.arange(51)*2., np.zeros(51)])
        rows, first, last, base, rev = choose(z)
        self.assertEqual((list(rows),list(first),list(last)), ([0],[6],[44]))
        self.assertAlmostEqual(base[0,6], 102.4)
        self.assertAlmostEqual(base[0,44], 102.4)
        np.testing.assert_array_equal(base[0,:6], z[0,:6])
        np.testing.assert_array_equal(rev[0,45:], z[0,45:])
        np.testing.assert_array_equal(base[:,6:45], rev[:,44:5:-1])
        np.testing.assert_array_equal(choose(z[:,::-1])[3], base[:,::-1])
        self.assertGreater(drop(base)[0], drop(rev)[0])

    def test_same_crossing_count_can_give_distinct_liquid_outcomes(self):
        _, _, _, base, rev = choose(path()[None])
        a, b = simulate(base,100), simulate(rev,100)
        self.assertEqual(a['episodes'][0], 2)
        self.assertEqual(b['episodes'][0], 2)
        c, _ = effects(a, a, b, drop(base)-drop(rev), 100)
        self.assertEqual(c['both_end'], 1)
        self.assertEqual(c['orig_only'], 1)
        self.assertEqual(c['deeper_only'], 1)
        flipped, _ = effects(b, b, a, drop(rev)-drop(base), 100)
        self.assertEqual(flipped['rev_only'], 1)
        self.assertEqual(flipped['deeper_only'], 1)

    def test_conditioning_and_drop_ties(self):
        def record(end, gap):
            return dict(end=np.array(end,bool), maxgap_m=np.array(gap), episodes=np.full(4,2))
        a = record([1,1,1,1],[100,0,100,100])
        b = record([0,1,1,1],[0,100,0,100])
        c, _ = effects(a, a, b, np.array([20,12,1,5]), 100)
        self.assertEqual(c['both_end'], 3)
        self.assertEqual(c['all_switch'], 3)
        self.assertEqual(c['both_switch'], 2)
        self.assertEqual(c['drop_pairs'], 2)
        self.assertEqual(c['deeper_only'], 0)
        self.assertEqual(c['shallower_only'], 1)


if __name__ == '__main__':
    unittest.main()
