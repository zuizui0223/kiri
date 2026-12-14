import unittest
import numpy as np
import pandas as pd
from scripts.physics_ml_temporal_anchor import anchor_probability, construct, MODELS

class TemporalAnchorTest(unittest.TestCase):
    def test_mean_and_order(self):
        p=np.array([.01,.002,.03,.15,.03])
        for mu in (.0001,.02,.6):
            q,b=anchor_probability(p,mu)
            self.assertAlmostEqual(float(q.mean()),mu,places=10)
            np.testing.assert_array_equal(np.argsort(q,kind="stable"),np.argsort(p,kind="stable"))
            self.assertEqual(q[2],q[4])
    def test_calendar_missingness_and_no_labels(self):
        frame=pd.DataFrame(dict(STATION=np.repeat(["a","b"],40),
            slot=list(range(40))*2))
        q=frame.iloc[list(range(34))+list(range(40,65))].copy()
        for k in MODELS:q["p_"+k]=np.linspace(.001,.1,len(q))
        q["p_physics_calibrated"]=.02
        d=construct(frame,q)
        a=d[d.STATION.eq("a")]
        b=d[d.STATION.eq("b")]
        self.assertEqual(int(a.p_anchor_hgb.notna().sum()),34)
        self.assertAlmostEqual(a.p_anchor_hgb.mean(),.02,places=10)
        self.assertAlmostEqual(a.p_halfanchor_hgb.mean(),(.02+a.p_hgb.mean())/2,places=10)
        self.assertTrue(b.p_anchor_hgb.isna().all())
        with self.assertRaises(ValueError):construct(frame.assign(fog=0),q)
    def test_extreme_invalid_input(self):
        with self.assertRaises(ValueError):anchor_probability([0.,.1],.02)
        with self.assertRaises(ValueError):anchor_probability([.1],0.)

if __name__=="__main__":unittest.main()
