import unittest
from types import SimpleNamespace
import numpy as np
from kiri.fog_hourly_ecology import HOURS,masks,contrast,phase_summary

class HourlyEcology(unittest.TestCase):
    def test_illumination(self):
        s=SimpleNamespace(lon=0.,lat=52.)
        m=masks(2021,s,s)
        i=np.flatnonzero((HOURS.month==6)&(HOURS.day==21)&(HOURS.hour==12))[0]
        j=np.flatnonzero((HOURS.month==6)&(HOURS.day==21)&(HOURS.hour==0))[0]
        self.assertTrue(m["warm_day"][i]);self.assertTrue(m["warm_night"][j])
        self.assertFalse((m["warm_day"]&m["warm_night"]).any())
        h=np.zeros(8760);l=h.copy();h[m["warm_night"]]=1.
        r={x["window"]:x for x in phase_summary([(h,l,np.zeros(8760),np.zeros(8760))]*4,s,s)}
        self.assertTrue(r["warm_night"]["retained"])
        self.assertTrue(r["warm_day"]["any_tie"])
    def test_synchronous_guard(self):
        s=SimpleNamespace(lon=0.,lat=52.)
        m=masks(2021,s,s)["warm_day"]
        h=np.ones(8760);l=np.zeros(8760)
        a=np.full(8760,-15.);b=np.full(8760,15.)
        r=contrast(h,l,a,b,m)
        self.assertFalse(r["supported"]);self.assertEqual(r["common_known"],int(m.sum()));self.assertEqual(r["synchronous"],0)
        b[:]=np.nan;l[:]=np.nan
        r=contrast(h,l,a,b,m)
        self.assertFalse(r["supported"]);self.assertIsNone(r["contrast"])
if __name__=="__main__":unittest.main()
