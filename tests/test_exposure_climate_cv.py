import unittest
import numpy as np
import pandas as pd
from kiri.exposure_climate_cv import crossfit,fit_predict,zone_gain
class ExposureClimateCVTest(unittest.TestCase):
    def test_fold_isolation(self):
        n=40
        d=pd.DataFrame(dict(STATION=[str(i) for i in range(n)],zone=np.repeat(list("ABCDE"),8),x=np.arange(n),y=np.linspace(.001,.03,n)))
        a,q=crossfit(d,"y",{"basic":["x"]})
        self.assertTrue(a["gate"])
        self.assertTrue(q.pred_basic.between(0,1).all())
        changed=d.copy();changed.loc[changed.zone.eq("A"),"y"]=.99
        _,z=crossfit(changed,"y",{"basic":["x"]})
        np.testing.assert_allclose(q.loc[q.zone.eq("A"),"pred_basic"],z.loc[z.zone.eq("A"),"pred_basic"])
        np.testing.assert_allclose(q.loc[q.zone.eq("A"),"pred_constant"],z.loc[z.zone.eq("A"),"pred_constant"])
    def test_gate(self):
        d=pd.DataFrame(dict(STATION=["a","b"],zone=["A","B"],x=[0.,1.],y=[.1,.2]))
        r,_=crossfit(d,"y",{"basic":["x"]})
        self.assertFalse(r["gate"])
    def test_gain(self):
        y=np.zeros(10);a=np.full(10,.1);b=np.full(10,.05)
        r=zone_gain(y,a,b,np.repeat(list("ABCDE"),2))
        self.assertAlmostEqual(r["gain"],.0075)
if __name__=="__main__":unittest.main()
