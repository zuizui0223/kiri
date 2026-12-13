import unittest
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from scripts.physics_ml_site_objective_calibration import learn,calibrate,OBJECTIVES,BOUNDS,transform_scores,BASE

class SiteObjectiveCalibrationTest(unittest.TestCase):
    def test_source_objectives_and_monotonicity(self):
        p=np.array([.01,.03,.12,.05,.2,.3,.4,.8,.07,.09,.15,.4])
        y=np.array([0,0,1,0,0,0,0,1,0,0,0,1])
        site=np.array(["a"]*4+["b"]*4+["c"]*4)
        for obj in OBJECTIVES:
            r=learn(p,y,site,obj)
            a,b=r["theta"]
            self.assertTrue(BOUNDS[0][0]<=a<=BOUNDS[0][1])
            self.assertTrue(BOUNDS[1][0]<=b<=BOUNDS[1][1])
            self.assertLessEqual(r["normalized_penalized_loss"],1+1e-8)
            self.assertAlmostEqual(roc_auc_score(y,p),roc_auc_score(y,calibrate(p,[a,b])))
    def test_target_outcomes_not_used(self):
        q=pd.DataFrame(dict(STATION=["a","b"],slot=pd.to_datetime(["2017-01-01","2017-01-02"],utc=True)))
        for k in BASE:q[k]=[.02,.15]
        c={k:{o:{"theta":[.1,1.2]} for o in OBJECTIVES} for k in BASE}
        a=transform_scores(q,c,.01)
        b=transform_scores(q.assign(fog=[1,0]),c,.01)
        pd.testing.assert_frame_equal(a,b)
        for k in BASE:
            np.testing.assert_allclose(a["half_"+k+"__original"],.5*q[k]+.005)

if __name__=="__main__":unittest.main()
