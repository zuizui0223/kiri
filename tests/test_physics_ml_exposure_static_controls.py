import unittest
import numpy as np
import pandas as pd
from scripts.physics_ml_exposure_static_controls import compare,MODELS,STATIC,SCORES

class StaticExposureControlTest(unittest.TestCase):
    def test_equal_complexity(self):
        for k in SCORES:
            self.assertEqual(MODELS["offset_"+k],STATIC+["log_"+k])
        self.assertIn("static_offset_km",MODELS["rich_offset"])
        self.assertNotIn("log_half_full",MODELS["rich_offset"])
    def test_target_labels_do_not_change_predictions(self):
        rng=np.random.default_rng(20)
        fields=sorted(set(sum(MODELS.values(),[])))
        def frame(n,offset):
            x=pd.DataFrame(rng.uniform(0,1,(n,len(fields))),columns=fields)
            x["STATION"]=[str(i+offset) for i in range(n)]
            x["zone"]=[str(i%6) for i in range(n)]
            x["observed_rate"]=np.where(np.arange(n)%3==0,.05,0.)
            x["n"]=100
            x["weather_coverage"]=1.
            x["known_n"]=100
            x["matched_n"]=100
            x["observed_fog"]=x.observed_rate*100
            return x
        a,b=frame(60,0),frame(36,100)
        r,p=compare(a,b,True)
        s,q=compare(a,b.assign(observed_rate=.01,observed_fog=1.),True)
        self.assertTrue(r["gate"] and s["gate"])
        for k in MODELS:
            np.testing.assert_allclose(p["pred_"+k],q["pred_"+k])
    def test_support_gate(self):
        x=pd.DataFrame(dict(observed_rate=[0.,.1],zone=["a","b"]))
        r,_=compare(x,x)
        self.assertFalse(r["gate"])

if __name__=="__main__":unittest.main()
