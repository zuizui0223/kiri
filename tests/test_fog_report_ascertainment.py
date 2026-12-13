import unittest
import numpy as np
import pandas as pd
from scripts.fog_pair_report_ascertainment import classification_bounds, summarize_bounds
from kiri.fog_report_ascertainment import measure,HOURS,DAYS
class ReportAscertainmentTest(unittest.TestCase):
    def frame(self):
        t=np.arange(HOURS)*60.
        a=dict(fog=np.ones(HOURS),time=t,visibility=np.full(HOURS,300.),code=np.ones(HOURS),type=np.full(HOURS,12.))
        b=dict(fog=np.zeros(HOURS),time=t,visibility=np.full(HOURS,10000.),code=np.zeros(HOURS),type=np.full(HOURS,15.))
        return a,b
    def test_same_type_and_code_gate(self):
        a,b=self.frame();z=measure(a,b,np.ones(DAYS,bool),10)
        self.assertAlmostEqual(z["fog_original"]["delta"],1.)
        self.assertFalse(z["fog_same_report_type"]["gate"])
        self.assertFalse(z["fog_both_codes"]["gate"])
        self.assertAlmostEqual(z["low_visibility_all"]["delta"],1.)
    def test_unclassified_partition(self):
        a,b=self.frame();a["fog"][:]=np.nan
        z=measure(a,b,np.ones(DAYS,bool),10)
        self.assertFalse(z["fog_original"]["gate"])
        self.assertAlmostEqual(z["unclassified_low_visibility"]["delta"],1.)
        self.assertAlmostEqual(z["confirmed_fog_all_visibility"]["delta"],0.)
        self.assertAlmostEqual(z["low_visibility_all"]["delta"],1.)
    def test_classification_bounds(self):
        a,b=self.frame()
        a["fog"][:]=np.nan
        z=measure(a,b,np.ones(DAYS,bool),10)
        self.assertAlmostEqual(z["contrast_lower_valid_visibility"]["delta"],0.)
        self.assertAlmostEqual(z["contrast_upper_valid_visibility"]["delta"],1.)
        a["fog"][:]=1.
        z=measure(a,b,np.ones(DAYS,bool),10)
        self.assertAlmostEqual(z["contrast_lower_valid_visibility"]["delta"],1.)
        self.assertAlmostEqual(z["contrast_upper_valid_visibility"]["delta"],1.)
        b["fog"][:]=np.nan
        b["visibility"][:]=300.
        z=measure(a,b,np.ones(DAYS,bool),10)
        self.assertAlmostEqual(z["contrast_lower_valid_visibility"]["delta"],0.)
        self.assertAlmostEqual(z["contrast_upper_valid_visibility"]["delta"],1.)
    def test_reverse_orientation(self):
        g=pd.DataFrame(dict(station_a=["a"]*2,station_b=["b"]*2,year=[2018]*2,frame=["full"]*2,direction=[-1]*2,
            mode=["contrast_lower_valid_visibility","contrast_upper_valid_visibility"],delta=[-.1,-.02]))
        w=classification_bounds(g)
        self.assertAlmostEqual(w.aligned_lower.iloc[0],.02)
        self.assertAlmostEqual(w.aligned_upper.iloc[0],.1)
        self.assertEqual(summarize_bounds(w)["robust_same"],1)
if __name__=="__main__":unittest.main()
