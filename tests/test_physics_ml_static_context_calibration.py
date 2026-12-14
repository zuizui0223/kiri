import unittest
import numpy as np
import pandas as pd
from scripts.physics_ml_static_context_calibration import fit_calibrators,score,SETS

class StaticContextCalibrationTest(unittest.TestCase):
    def test_same_calibration_features_and_frozen_score(self):
        rng=np.random.default_rng(19)
        n=100
        q=pd.DataFrame(dict(STATION=[str(i) for i in range(n)],
            slot=pd.date_range("2024-01-01",periods=n,freq="h",tz="UTC"),
            margin=rng.normal(size=n),elev_km=rng.uniform(0,2,n),
            offset_km=rng.normal(0,.2,n)))
        q["abs_offset_km"]=abs(q.offset_km)
        q["lowest_km"]=q.elev_km+.002-q.offset_km
        q["margin_elev"]=q.margin*q.elev_km
        q["margin_offset"]=q.margin*q.offset_km
        y=(q.margin+q.offset_km>0).astype(int)
        m=fit_calibrators(q,y)
        a=score(q,m)
        b=score(q.assign(fog=1-y),m)
        for k in SETS:
            np.testing.assert_allclose(a["cal_"+k],b["cal_"+k])
            self.assertTrue(a["cal_"+k].between(0,1).all())
        with self.assertRaises(ValueError):fit_calibrators(q,np.zeros(n))

if __name__=="__main__":unittest.main()
