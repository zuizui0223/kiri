"""Forced-air and paired standardization checks. No archived terrain required."""
import unittest
import numpy as np
from scripts.lee_common_air import LCLS,T0,P0,WIND,humidity,paths,evaluate
from scripts.lee_model import integrate


class CommonAirTest(unittest.TestCase):
    def test_cloud_base(self):
        z = np.tile(np.linspace(0, 850, 51), (len(LCLS),1))
        args = [np.full(len(z), a) for a in [T0, P0]]
        q = np.array([humidity(level) for level in LCLS])
        d = integrate(z, *args, q, np.full(len(z), WIND), np.array(LCLS))
        np.testing.assert_allclose(d['D_exact'], LCLS, atol=1e-6)
        self.assertTrue((np.diff(q)<0).all())

    def test_direction_and_missing(self):
        y,x = np.indices((121,121))
        site = dict(grid=(x+2*y).astype(float),r=np.array([60]),c=np.array([60]),
                    h=np.array([180.]),dx=np.array([100.]),dy=100.)
        self.assertAlmostEqual(paths(site,0.)[0,0],80.)
        self.assertAlmostEqual(paths(site,90.)[0,0],230.)
        site['grid'][10,60] = np.nan
        with self.assertRaisesRegex(ValueError, 'outside valid DSM'):
            paths(site,0.)

    def test_matched_endpoints(self):
        # Different availability, same reformation share within each cell.
        X = np.array([[[[10, 5],[10, 5],[5,0],[5,0]]],
                      [[[4, 10],[4, 10],[2,0],[2,0]]]], float)
        res = evaluate(X,np.array([.5,.5]),np.full((2,2),10.))
        self.assertLess(res['delta_reformed_end_pp'],0.)
        self.assertEqual(res['delta_reformed_shared_end_pp'],0.)
        self.assertAlmostEqual(res['shared_mass_pct'],45.)
