import unittest
import numpy as np
import pandas as pd
from scripts.physics_ml_local_thermo import weights,interpolate,adjust_temperature,difference_metrics,requests

class LocalThermoTest(unittest.TestCase):
    def test_native_interpolation_and_wrap(self):
        lat=np.array([.25,0.])
        lon=np.arange(0.,360.,.25)
        f=np.repeat(lat[:,None],len(lon),axis=1)
        iy,ix,w=weights([.125,0.,.25],[359.875,-.25,360.],lat,lon)
        np.testing.assert_allclose(w.sum(axis=1),1)
        np.testing.assert_allclose(interpolate(f,iy,ix,w),[.125,0.,.25])
        field=np.zeros_like(f);field[:,0]=2.;field[:,-1]=4.
        self.assertAlmostEqual(interpolate(field,iy,ix,w)[0],3.)
    def test_zero_weight_missing(self):
        lat=np.array([0.,.25]);lon=np.arange(0.,360.,.25)
        f=np.full((2,len(lon)),np.nan);f[0,0]=7
        iy,ix,w=weights([0.],[0.],lat,lon)
        self.assertEqual(interpolate(f,iy,ix,w)[0],7.)
        iy,ix,w=weights([.125],[0.],lat,lon)
        self.assertTrue(np.isnan(interpolate(f,iy,ix,w)[0]))
    def test_lapse_guard(self):
        a,b=adjust_temperature(np.array([280.,280.]),np.array([278.,278.]),[100.,700.],[0.,0.])
        self.assertAlmostEqual(a[0],279.35)
        self.assertAlmostEqual(b[0],277.82)
        self.assertTrue(np.isnan(a[1]))
    def test_metric_ties(self):
        r=difference_metrics([1.,-1.,0.],[0.,-1.,0.])
        self.assertEqual(r["informative_observed"],2)
        self.assertAlmostEqual(r["sign_agreement"],.75)
        self.assertAlmostEqual(r["mae"],1/3)
    def test_label_free_requests(self):
        row=dict(panel="lag1",slot=pd.Timestamp("2021-05-01T03:00:00Z"),station_a="001",station_b="002",fog=1)
        for side in ("a","b"):
            for k,v in [("LATITUDE",45.),("LONGITUDE",-75.),("ELEVATION",10.)]:
                row[k+"_"+side+"_lag1"]=v
        q=requests(pd.DataFrame([row]))
        self.assertEqual(len(q),2)
        self.assertNotIn("fog",q)
        self.assertTrue(q.slot.eq(pd.Timestamp("2021-05-01T02:00:00Z")).all())

if __name__=="__main__":unittest.main()
