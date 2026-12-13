import unittest
import numpy as np
from kiri.probability_diagnostics import calibration_diagnostics,reliability
class ProbabilityDiagnosticsTest(unittest.TestCase):
    def test_calibrated_groups(self):
        p=np.repeat([.1,.3,.7,.9],100)
        y=np.concatenate([np.r_[np.ones(k),np.zeros(100-k)] for k in (10,30,70,90)])
        d=calibration_diagnostics(y,p)
        self.assertAlmostEqual(d["intercept_slope_fixed_one"],0.,places=7)
        self.assertAlmostEqual(d["intercept_joint"],0.,places=5)
        self.assertAlmostEqual(d["slope"],1.,places=5)
    def test_constant_and_single_class(self):
        d=calibration_diagnostics([0,1],[.1,.1])
        self.assertGreater(d["intercept_slope_fixed_one"],0)
        self.assertIsNone(d["slope"])
        self.assertIsNone(calibration_diagnostics([0,0],[.1,.2])["intercept_slope_fixed_one"])
    def test_bins_include_one(self):
        self.assertEqual(sum(r["n"] for r in reliability([0,0,1,1],[0,.01,.5,1.])),4)
if __name__=="__main__":unittest.main()
