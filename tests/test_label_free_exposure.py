import unittest
import numpy as np
import pandas as pd
from scripts.label_free_exposure import query_plan,mask_scores
from scripts.probability_calendar_panel import schedule
from kiri.exposure_bounds import summarize_stations
class LabelFreeExposureTest(unittest.TestCase):
    def test_metadata_plan_only(self):
        p=dict(year=2020,sites=[{"id":"a","LON":-90.,"LAT":40.,"ELEV(M)":100.}],schedule=schedule().astype(str).tolist())
        q=query_plan(p)
        self.assertGreater(len(q),0);self.assertLess(len(q),192)
        self.assertNotIn("fog",q);self.assertFalse(q.duplicated(["STATION","slot"]).any())
        self.assertTrue(q.nominal_illumination.eq("night").all())
    def test_same_scores_mask(self):
        q=pd.DataFrame(dict(STATION=["a"]*3,slot=[1,2,3],p=[.1,.2,.3],supported=[True,True,True],fog=[0,np.nan,1]))
        v=mask_scores(q,[True,False,True])
        a=summarize_stations(q).iloc[0];b=summarize_stations(v).iloc[0]
        self.assertAlmostEqual(a.score_lower,.2);self.assertAlmostEqual(a.score_upper,.2)
        self.assertAlmostEqual(b.score_lower,.4/3);self.assertAlmostEqual(b.score_upper,1.4/3)
        self.assertEqual(a.n_known,b.n_known)
        self.assertEqual(v.loc[0,"p"],q.loc[0,"p"])
        self.assertTrue(np.isnan(v.loc[1,"p"]))
if __name__=="__main__":unittest.main()
