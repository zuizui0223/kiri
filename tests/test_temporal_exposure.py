import unittest
import numpy as np
from kiri.temporal_exposure import expected_flows,ratio,rate_metrics,site_bootstrap_gain
class TemporalExposureTest(unittest.TestCase):
    def test_flow_identity(self):
        a=np.array([.2,.5]);c=np.array([.1,.2]);d=np.array([.6,.7])
        b=(1-a)*c+a*d
        onset,ret=expected_flows(a,b,c,d)
        np.testing.assert_allclose(onset,[.08,.1])
        np.testing.assert_allclose(ret,[.12,.35])
        with self.assertRaises(ValueError):expected_flows(a,b+.1,c,d)
    def test_undefined_persistence(self):
        np.testing.assert_allclose(ratio([0,2],[0,4]),[np.nan,.5],equal_nan=True)
    def test_spatial_metrics(self):
        s=rate_metrics([0.,.1,.2],[0.,.05,.1])
        self.assertAlmostEqual(s["spearman"],1.)
        self.assertAlmostEqual(s["bias"],-.05)
        g=site_bootstrap_gain([0.]*10,[.1]*10,[.05]*10)
        self.assertAlmostEqual(g["gain"],.0075)
if __name__=="__main__":unittest.main()
