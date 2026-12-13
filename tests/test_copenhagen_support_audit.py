import unittest
import numpy as np
import pandas as pd
from kiri.copenhagen_fog_support import event_intervals
from kiri.copenhagen_support_audit import audit,calendar,event_mask
class SupportAudit(unittest.TestCase):
    def test_exact_gate_and_boundary(self):
        e=event_intervals(pd.DataFrame({"_id":["x"],"eventDate":["2000-05-01/2000-05-08"]}))
        site=dict(lat=55.7,lon=12.55)
        full,day,night=calendar(2000,site)
        y=pd.Series(0.,index=full)
        a,b=e.start.iloc[0],e.end.iloc[0]
        x=event_mask(day,night,a,b,"interior")
        z=event_mask(day,night,a,b,"start_inclusive")&~x
        self.assertTrue(z.any());y.loc[z]=1.
        r,m,p=audit(e,{2000:y},site)
        self.assertEqual(int(r.loc[r["mode"].eq("interior"),"positive"].iloc[0]),0)
        self.assertGreater(int(r.loc[r["mode"].eq("start_inclusive"),"positive"].iloc[0]),0)
        self.assertTrue(r.supported.all())
        self.assertEqual(int(p.positive.sum()),int(y.eq(1).sum()))
        y.loc[x]=np.nan
        r,_,_=audit(e,{2000:y},site)
        self.assertFalse(r.loc[r["mode"].eq("interior"),"supported"].iloc[0])
    def test_no_supported_events(self):
        e=event_intervals(pd.DataFrame({"_id":["x"],"eventDate":["2000-05-01/2000-05-08"]}))
        site=dict(lat=55.7,lon=12.55)
        full,_,_=calendar(2000,site)
        y=pd.Series(np.nan,index=full)
        r,m,p=audit(e,{2000:y},site)
        self.assertEqual(len(r),3)
        self.assertFalse(r.supported.any())
        self.assertTrue(r.rate.isna().all())
        self.assertEqual(set(r.failure),{"no_known"})
        self.assertEqual(int(p.known.sum()),0)
if __name__=="__main__":unittest.main()
