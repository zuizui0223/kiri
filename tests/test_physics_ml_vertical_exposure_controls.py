import unittest
import numpy as np
import pandas as pd
from scripts.physics_ml_vertical_exposure_controls import EVENT_FEATURES,SITE_MODELS,NAMES,site_report

class VerticalExposureControlsTest(unittest.TestCase):
    def test_surface_features_and_equal_site_complexity(self):
        self.assertNotIn("era5_lowest_lwc",EVENT_FEATURES["surface"])
        self.assertIn("era5_lowest_lwc",EVENT_FEATURES["full"])
        self.assertEqual(EVENT_FEATURES["surface_elev"],EVENT_FEATURES["surface"]+["ELEVATION"])
        self.assertNotIn("era5_lwc_at_2m",EVENT_FEATURES["thermo_cover"])
        for k in NAMES:
            self.assertEqual(len(SITE_MODELS["rich_"+k]),len(SITE_MODELS["rich"])+1)
    def test_source_only_regression(self):
        rng=np.random.default_rng(14)
        fs=sorted(set(sum(SITE_MODELS.values(),[])))
        def frame(n,offset):
            d=pd.DataFrame(rng.uniform(0,1,(n,len(fs))),columns=fs)
            d["STATION"]=[str(offset+i) for i in range(n)]
            d["zone"]=[str(i%6) for i in range(n)]
            d["observed_rate"]=np.where(np.arange(n)%3==0,.05,0.)
            for k in NAMES:d["mean_"+k]=.01
            d["weather_coverage"]=1.;d["known_n"]=100;d["matched_n"]=100
            d["n"]=100;d["observed_fog"]=d.observed_rate*100
            return d
        a,b=frame(60,0),frame(36,100)
        r,z=site_report(a,b)
        self.assertTrue(r["gate"])
        s,w=site_report(a,b.assign(observed_rate=0.01,observed_fog=1.))
        self.assertTrue(s["gate"])
        np.testing.assert_allclose(z.pred_rich_hybrid,w.pred_rich_hybrid)
        self.assertEqual(len(z),len(b))

if __name__=="__main__":unittest.main()
