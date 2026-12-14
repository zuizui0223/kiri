import unittest
import numpy as np
import pandas as pd
from scipy.special import expit
from scripts.physics_ml_residual import (
    physics_proxy, monotone_prior, prior_margin, dm, raw_xgb,
    safe_logit, station_rank, auc_delta, FS, PROXY, XGB_PARAMS)
import xgboost as xgb

class PhysicsMLResidualTest(unittest.TestCase):
    def test_geometry_and_missingness(self):
        d=pd.DataFrame(dict(era5_profile_ok=[True,True,True,True,False],
            era5_nearest_liquid_level_offset_m=[2.,102.,-98.,np.nan,np.nan]))
        q=physics_proxy(d)
        np.testing.assert_allclose(q[:4],[1.,np.exp(-.5),np.exp(-.5),0.])
        self.assertTrue(np.isnan(q[-1]))
    def test_monotone_training_prior(self):
        s=np.array([0,.1,.2,.5,.8,1.])
        y=np.array([0,0,0,1,1,1])
        b=monotone_prior(s,y)
        self.assertGreaterEqual(b[1],0)
        self.assertTrue(np.all(np.diff(expit(b[0]+b[1]*safe_logit(s)))>=0))
        reverse=monotone_prior(s,1-y)
        self.assertAlmostEqual(reverse[1],0.,places=5)
    def test_xgb_uses_offset_at_prediction(self):
        d=pd.DataFrame({k:np.arange(6,dtype=float) for k in FS})
        d[PROXY]=np.array([0,.1,.2,.5,.8,1.])
        d["fog"]=[0,0,0,1,1,1]
        b=np.array([-3.,.5])
        m=xgb.train(XGB_PARAMS,dm(d,b,labelled=True),num_boost_round=0)
        np.testing.assert_allclose(raw_xgb(m,d,b),prior_margin(d,b),rtol=0,atol=1e-5)
    def test_rank_and_paired_auc(self):
        d=pd.DataFrame(dict(STATION=np.repeat(list("ABCDE"),2),
             fog=[0,1]*5,a=[.2,.8]*5,b=[.8,.2]*5))
        self.assertAlmostEqual(auc_delta(d,"a","b","STATION",draws=20)["delta"],-1.)
        self.assertEqual(station_rank(d,"a",min_slots=3)["stations"],0)
        self.assertIsNone(station_rank(d,"a",min_slots=2)["spearman"])

if __name__=="__main__":
    unittest.main()
