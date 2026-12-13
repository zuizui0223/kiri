import unittest
import numpy as np
from kiri.observed_calendar_sampling import schedules,counts,transitions,sample_one
class ObservedCalendarSamplingTest(unittest.TestCase):
    def test_calendars(self):
        d=schedules()
        for k,n in [("sparse192:d0_u0",192),("sparse384:u0",384),("cluster192:d0",192),("window1080:d0",1080),("spread1080:u0",1080),("window1440:original",1440),("all_year_6h:u0",1460)]:
            self.assertEqual(int(d[k][2].sum()),n)
        self.assertFalse(np.any(d["all_year_6h:u0"][2][1:]&d["all_year_6h:u0"][2][:-1]))
    def test_missing_and_disjoint(self):
        y=np.array([0.,1.,1.,np.nan,1.,0.]);t=np.array([0.,60.,120.,np.nan,240.,300.])
        m=np.array([True,True,False,False,True,True])
        r=sample_one(y,t,m,[{"start":1,"end":2}])
        self.assertEqual(r["sample_known"],4);self.assertEqual(r["complement_known"],1)
        self.assertEqual(r["sample_edges"],2);self.assertEqual(r["sample_onsets"],1)
        self.assertEqual(r["complement_edges"],0);self.assertEqual(r["runs_captured"],1)
        self.assertEqual(r["runs_two_reports"],0)
    def test_timing(self):
        r=transitions([0.,1.,1.],[0.,120.,180.],[True]*3)
        self.assertEqual(r["edges"],1);self.assertEqual(r["joint"],1);self.assertEqual(r["onsets"],0)
if __name__=="__main__":unittest.main()
