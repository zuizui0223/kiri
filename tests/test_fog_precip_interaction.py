import unittest
import numpy as np
import pandas as pd
from kiri.fog_precip_interaction import joint_support,panel

class Interaction(unittest.TestCase):
    def test_missing_quadrant(self):
        a=pd.DataFrame(dict(fog=[0.,0.,1.,1.],log_precipitation=[0.,0.,1.,1.],region=["a","b","c","d"]))
        ok,r,_,_=joint_support(a,a)
        self.assertFalse(ok)
        self.assertEqual(r["validation_01"]["sites"],0)
    def test_synthetic_compensation(self):
        rng=np.random.default_rng(54);n=320
        s=pd.DataFrame(dict(station=[str(i) for i in range(n)],temperature=rng.normal(size=n),
            log_precipitation=rng.uniform(5,8,n),elevation=rng.normal(size=n),
            lat=rng.normal(size=n),lon=rng.normal(size=n),fog=rng.uniform(0,.1,n),
            region=[str(i//10) for i in range(n)],split=np.where(np.arange(n)<160,"discovery","validation")))
        f=(s.fog-.05)*50;p=(s.log_precipitation-6.5)
        z=np.column_stack([f-3*f*p,-f+2*f*p,.4*f,np.full(n,-2.)])
        a=np.exp(z-z.max(axis=1)[:,None]);a/=a.sum(axis=1)[:,None]
        rows=[]
        for i in range(n):
            for k,v in zip(("pos","neg","mid",f"rare{i}"),rng.multinomial(100,a[i])):
                if v:rows.append(dict(station=str(i),sp=k,n=v))
        r,sp=panel(pd.DataFrame(rows),s)
        self.assertEqual(r["status"],"tested",r)
        self.assertTrue(r["interaction"]["positive"],r)
        self.assertEqual(r["contrast_status"],"tested_relative_to_other",r)
        a={x["sp"]:x for x in sp}
        self.assertTrue(a["pos"]["compensation_shaped_relative_signal"],a["pos"])
if __name__=="__main__":unittest.main()
