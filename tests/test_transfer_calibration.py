import unittest
import numpy as np
import pandas as pd
from scipy.special import expit
from kiri.transfer_calibration import offset_fit,fit_slope,logits,fold_id
from scripts.crossfit_transfer_calibration import partitions,assign_folds
class TransferCalibrationTests(unittest.TestCase):
    def test_intercept(self):
        z=logits([.2]*10);y=np.r_[1.,np.zeros(9)]
        a=offset_fit(z,y)
        self.assertAlmostEqual(expit(z+a).mean(),.1)
        self.assertLess(a,0.)
    def test_monotone_and_shrinkage(self):
        p=np.repeat([.1,.3,.7,.9],100)
        y=np.concatenate([np.r_[np.ones(k),np.zeros(100-k)] for k in (10,30,70,90)])
        a,b=fit_slope(logits(p),y)
        self.assertAlmostEqual(a,0.,places=5);self.assertAlmostEqual(b,1.,places=5)
        self.assertGreater(offset_fit(np.zeros(4),np.ones(4),4.),0.)
    def test_rare_event_extreme_logits(self):
        # Sparse, near-boundary probabilities are difficult for a generic
        # two-dimensional line-search optimizer.
        z=logits(np.r_[np.repeat(1e-9,2500),np.repeat(.002,2000),np.repeat(.98,20)])
        y=np.zeros(len(z));y[[3,2501,3000,4510]]=1.
        a,b=fit_slope(z,y)
        self.assertTrue(np.isfinite(a+b))
        self.assertGreaterEqual(b,0.);self.assertLessEqual(b,5.)
        self.assertAlmostEqual(expit(a+b*z).mean(),y.mean(),places=10)
        self.assertLess(abs(np.dot(expit(a+b*z)-y,z)+b-1.),1e-6)
    def test_zero_slope_boundary(self):
        z=np.r_[np.repeat(-10.,100),np.repeat(10.,100)]
        y=np.r_[np.ones(100),np.zeros(100)]
        a,b=fit_slope(z,y)
        self.assertAlmostEqual(b,0.);self.assertAlmostEqual(a,0.)
    def test_upper_slope_boundary(self):
        z=np.r_[np.repeat(-.2,2000),np.repeat(.2,2000)]
        y=np.r_[np.zeros(2000),np.ones(2000)]
        a,b=fit_slope(z,y)
        self.assertAlmostEqual(b,5.);self.assertAlmostEqual(a,0.)
    def test_partition_no_leakage_and_complete_test(self):
        d=pd.DataFrame([dict(STATION=str(s),day=str(t),LONGITUDE=-100+3*s,LATITUDE=40.) for s in range(30) for t in range(30)])
        d=assign_folds(d)
        seen=[]
        for i,j,tr,te in partitions(d,"new_sites_and_dates"):
            self.assertFalse(set(tr.STATION)&set(te.STATION))
            self.assertFalse(set(tr.day)&set(te.day))
            self.assertFalse(set(tr.spatial_block)&set(te.spatial_block))
            seen.extend(te.index.tolist())
        self.assertEqual(sorted(seen),list(d.index))
    def test_stable_fold(self):
        self.assertEqual(fold_id("one","day"),fold_id("one","day"))
if __name__=="__main__":unittest.main()
