import unittest
import numpy as np
import pandas as pd
from kiri.fog_record_availability import make_days,conditional_reference,match_summary,evaluate
from kiri.fog_daily import match_days

class Availability(unittest.TestCase):
    def test_zeros_are_recording_zeros(self):
        w=pd.DataFrame(dict(station="a",day=["2024-06-03","2024-06-04","2024-06-05","2024-06-06"],
            fog=[1,0,0,0],temperature=20.,wind=2.,depression=1.))
        c=pd.DataFrame(dict(station=["a"],day=["2024-06-04"],sp=["s"],n=[2]))
        q=make_days(w,c)
        self.assertEqual(q.n.tolist(),[0,2,0,0])
        r=conditional_reference(q)
        self.assertAlmostEqual(r["expected_fog_recorded_days"],.25)
        self.assertAlmostEqual(r["reference_probability_zero"],.75)
        self.assertEqual(r["observed_fog_recorded_days"],0)
        s=pd.DataFrame(dict(station=["a"],region=["r"],split=["discovery"]))
        a,_=match_summary(q,match_days(w),s)
        self.assertEqual(a["clear_only"],1)
        self.assertEqual(a["fog_recorded"],0)
        self.assertEqual(a["status"],"descriptive_only")
    def test_neither_recorded_retained(self):
        w=pd.DataFrame(dict(station="a",day=["2024-06-03","2024-06-04"],
            fog=[1,0],temperature=20.,wind=2.,depression=1.))
        c=pd.DataFrame(columns=["station","day","sp","n"])
        s=pd.DataFrame(dict(station=["a"],region=["r"],split=["validation"]))
        r=evaluate(w,c,s)
        a=r["weather_only_matches"]["temperature_wind"]
        self.assertEqual(a["neither"],1)
        self.assertEqual(a["pairs"],1)
    def test_impossible_zero_reference(self):
        d=pd.DataFrame(dict(station="a",day=["2024-06-03","2024-06-04"],fog=[1,0],recorded=[True,True]))
        self.assertEqual(conditional_reference(d)["reference_probability_zero"],0.)
if __name__=="__main__":unittest.main()
