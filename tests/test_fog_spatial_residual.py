import unittest
import numpy as np
import pandas as pd
from kiri.fog_spatial_residual import predict,select,chord,CANDIDATES
from kiri.climate_fog_pair_capacity import GROUPS
from kiri.exposure_climate_cv import fit_predict
class SpatialResidualTest(unittest.TestCase):
    def test_source_model_and_dateline(self):
        fields=[k for v in GROUPS.values() for k in v]
        a=pd.DataFrame(dict(STATION=[str(i) for i in range(30)],block=[str(i) for i in range(30)],LATITUDE=np.linspace(-10,10,30),LONGITUDE=np.linspace(150,179,30),observed_frequency=np.linspace(0,.1,30)))
        b=pd.DataFrame(dict(STATION=["b"],block=["b"],LATITUDE=[10.],LONGITUDE=[-179.]))
        for k in fields:a[k]=np.linspace(1,3,30);b[k]=3.
        p,d=predict(a,b,fields)
        self.assertEqual(set(p),set(CANDIDATES))
        np.testing.assert_allclose(p["rich"],fit_predict(a[fields],a.observed_frequency,b[fields]),rtol=0,atol=1e-12)
        self.assertLess(d["nearest_km"][0],300)
        self.assertTrue(all(np.isfinite(x).all() and ((x>=0)&(x<=1)).all() for x in p.values()))
    def test_select_baseline_tie(self):
        self.assertEqual(select({"rich":{"rmse":1},"spatial_100":{"rmse":1}},("rich","spatial_100")),"rich")
if __name__=="__main__":unittest.main()
