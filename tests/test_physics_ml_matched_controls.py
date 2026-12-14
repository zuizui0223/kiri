import unittest
import numpy as np
import pandas as pd
from scripts.physics_ml_context_gate import weight
from scripts.physics_ml_matched_controls import fit_controls,make_predictions,cluster_gain

class MatchedControlsTest(unittest.TestCase):
    def test_equal_complexity_and_guard(self):
        d=pd.DataFrame(dict(slot=pd.to_datetime(["2024-01-01","2024-02-01","2024-03-01"],utc=True),
            split=["cal"]*3,fog=[0,1,0],p_physics_calibrated=[.1,.8,.1],
            p_hgb=[.2,.5,.2],p_xgb=[.1,.6,.1],p_xgb_offset=[.2,.7,.2]))
        old={m:{"global_weight":weight(d.fog,d.p_physics_calibrated,d["p_"+m])}
             for m in ("hgb","xgb","xgb_offset")}
        c=fit_controls(d,.1,old)
        v=make_predictions(d,"hgb",c)
        np.testing.assert_allclose(v.half_physics,[.15,.65,.15])
        np.testing.assert_allclose(v.half_prior,[.15,.3,.15])
        for k in ("opt_physics","opt_prior","opt_physmean","ml_ensemble"):
            self.assertTrue(v[k].between(0,1).all())
        with self.assertRaises(ValueError):fit_controls(d.assign(split="test"),.1,old)
        with self.assertRaises(ValueError):fit_controls(d.assign(slot=d.slot-pd.DateOffset(years=1)),.1,old)
        with self.assertRaises(ValueError):fit_controls(d,.1,{m:{"global_weight":0.99 if old[m]["global_weight"]<.9 else 0.01} for m in old})
    def test_cluster_aggregation(self):
        d=pd.DataFrame({"fog":[0,1,0],"a":[.5,.5,.5],"b":[0,1,0],"station":["a","a","b"]})
        r=cluster_gain(d,"a","b","station")
        self.assertAlmostEqual(r["estimate"],.25)
        self.assertEqual(r["interval"],[.25,.25])
        self.assertEqual(r["clusters"],2)

if __name__=="__main__":unittest.main()
