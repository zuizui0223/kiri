import unittest
import numpy as np
import pandas as pd
from scripts.physics_ml_exposure_increment import summarize,eligible,evaluate,SETS

class ExposureIncrementTest(unittest.TestCase):
    def test_full_weather_mean_independent_of_reporting(self):
        p=pd.DataFrame(dict(STATION=["0001"]*40,slot=pd.date_range("2020-01-01",periods=40,freq="h",tz="UTC"),
            LATITUDE=40.,LONGITUDE=-80.,ELEVATION=100.,fog=[1.]+[0.]*29+[np.nan]*10,
            p_hgb=np.linspace(.01,.4,40),p_physics_calibrated=.02))
        w=p.drop(columns=["fog","p_hgb","p_physics_calibrated"]).assign(
            surface_t_K=280.,surface_depression_K=1.,wind10_ms=2.,
            era5_lowest_rh_water=.9,era5_lowest_cloud_fraction=.5,era5_lowest_lwc=.02,
            era5_lwc_at_2m=np.nan,era5_nearest_liquid_level_offset_m=2.,era5_profile_ok=True)
        s=summarize(p,w,2020)
        self.assertEqual(s.matched_n.iloc[0],30)
        self.assertAlmostEqual(s.observed_rate.iloc[0],1/30)
        self.assertAlmostEqual(s.hgb_mean.iloc[0],p.p_hgb.mean())
        self.assertAlmostEqual(s.weather_coverage.iloc[0],1.)
        self.assertEqual(len(eligible(s)),1)
        self.assertEqual(len(eligible(s,True)),0)
        x=summarize(p.assign(fog=np.nan),w,2020)
        self.assertAlmostEqual(x.hgb_mean.iloc[0],s.hgb_mean.iloc[0])
        self.assertTrue(np.isnan(x.observed_rate.iloc[0]))
    def test_blocked_gate(self):
        z=pd.DataFrame(dict(zone=["a"],observed_rate=[0.]))
        r,_=evaluate(z,z,"transfer")
        self.assertFalse(r["gate"])

if __name__=="__main__":unittest.main()
