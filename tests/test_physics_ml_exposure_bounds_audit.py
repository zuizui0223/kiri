import unittest
import numpy as np
import pandas as pd
from scripts.physics_ml_exposure_bounds_audit import rate_bounds,loss_gain_bounds,sensitivity_bounds,pair_order,sensitivity

class ExposureBoundsAuditTest(unittest.TestCase):
    def test_rate_bounds_and_gain(self):
        lo,hi=rate_bounds([2,0],[8,10],[10,10])
        np.testing.assert_allclose(lo,[.2,0])
        np.testing.assert_allclose(hi,[.4,0])
        a,b=np.array([.1,.5]),np.array([.3,.1])
        l,h=loss_gain_bounds(a,b,lo,hi)
        for y in np.linspace(0,1,11):
            q=lo+(hi-lo)*y
            gain=(a-q)**2-(b-q)**2
            self.assertTrue(np.all(gain>=l-1e-12) and np.all(gain<=h+1e-12))
        with self.assertRaises(ValueError):rate_bounds([2],[1],[3])
    def test_sensitivity_and_orders(self):
        lo,hi=sensitivity_bounds([2],[5],[10],0)
        np.testing.assert_allclose(lo,[.4])
        np.testing.assert_allclose(hi,[.4])
        lo,hi=sensitivity_bounds([2],[5],[10],1)
        np.testing.assert_allclose(lo,[.2])
        np.testing.assert_allclose(hi,[.7])
        r=pair_order([.2,.8],[.9,.1],[0.,.7],[.3,1.])
        self.assertEqual(r["identified_pairs"],1)
        self.assertEqual(r["concordance_a"],1.)
        self.assertEqual(r["concordance_b"],0.)
    def test_tipping_point(self):
        d=pd.DataFrame(dict(observed_fog=[2],known_n=[5],n=[10],a=[.1],b=[.4]))
        r=sensitivity(d,"a","b",[1.])
        self.assertAlmostEqual(r["first_delta_allowing_nonpositive_gain"],.3)
        self.assertFalse(r["positive_under_unrestricted_missingness"])

if __name__=="__main__":unittest.main()
