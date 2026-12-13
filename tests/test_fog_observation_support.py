import unittest
import numpy as np
import pandas as pd
from kiri.fog_observation_support import bands,ordering,common_contrast,align_calendar,COMMON
class ObservationSupport(unittest.TestCase):
    def test_worst_case(self):
        d=pd.DataFrame(dict(rate=[.01,.03],coverage=[.9,.95]))
        l,u=bands(d,1.)
        self.assertTrue(np.allclose(l,[.009,.0285]))
        self.assertTrue(np.allclose(u,[.109,.0785]))
        self.assertEqual(ordering(l[:1],u[:1],l[1:],u[1:]).item(),0)
        l,u=bands(d,.01)
        self.assertEqual(ordering(l[:1],u[:1],l[1:],u[1:]).item(),1)
    def test_calendar(self):
        cal=pd.date_range("2024-01-01","2025-01-01",freq="6h",inclusive="left",tz="UTC")
        x=pd.Series(0.,index=cal)
        x.loc[(cal.month==2)&(cal.day==29)]=1
        a=align_calendar(x,2024)
        self.assertEqual(len(a),1460);self.assertEqual(a.sum(),0)
        b=a.copy();b[:10]=1
        r=common_contrast([a,b],[-1,1])
        self.assertAlmostEqual(r["contrast"],10/1460)
        b[:400]=np.nan
        self.assertFalse(common_contrast([a,b],[-1,1])["supported"])
if __name__=="__main__":unittest.main()
