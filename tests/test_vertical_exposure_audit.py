import unittest
import numpy as np
import pandas as pd
from kiri.vertical_exposure_audit import match_labels,summarize_sites,spatial_cv
class VerticalExposureAuditTest(unittest.TestCase):
    def frame(self):
        d=pd.DataFrame(dict(STATION=["a","a","b"],slot=[1,2,1],LATITUDE=[10.]*3,LONGITUDE=[20.]*3,ELEVATION=[100.,100.,200.],
          native_lat=[10.]*3,native_lon=[20.]*3,point_source=["original_lower18","unresolved","original_lower18"],
          point_rh=[.9,np.nan,.8],point_cloud_fraction=[.3,np.nan,.2],point_lwc_g_m3=[.02,np.nan,.01],
          p_hgb=[.1,np.nan,.2],p_logistic=[.15,np.nan,.25],lowest_center_gpm=[90.,110.,180.],zone=["a","a","b"],block=["1","1","2"]))
        o=d.drop(columns=["p_hgb","p_logistic"]).copy();o["fog"]=[1,0,1];o.loc[2,"ELEVATION"]=205.
        return d,o
    def test_geometry_and_missing_support(self):
        d,o=self.frame();q=match_labels(d,o,1)
        self.assertEqual(q.fog.notna().sum(),2);self.assertEqual(q.common.sum(),1)
        s=summarize_sites(q).set_index("STATION")
        self.assertAlmostEqual(s.loc["a","p_hgb_lower"],.05)
        self.assertAlmostEqual(s.loc["a","p_hgb_upper"],.55)
        self.assertEqual(s.loc["b","known"],0)
        v=match_labels(d,o,10);self.assertEqual(v.common.sum(),2)
    def test_gate(self):
        d,o=self.frame();s=summarize_sites(match_labels(d,o,1))
        r,_=spatial_cv(s[s.common.ge(1)])
        self.assertFalse(r["gate"])
if __name__=="__main__":unittest.main()
