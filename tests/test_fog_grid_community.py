import unittest
import numpy as np
import pandas as pd
from kiri.fog_grid_community import prep,weights,panel

class Grid(unittest.TestCase):
    def test_weights(self):
        d=pd.DataFrame(dict(cell_id=["a","b","c"],native_id=["n","n","m"],region=["r","r","q"],
            split=["discovery","discovery","validation"],coverage=[1.,1.,1.],fog=[.2,.6,.3],
            temperature=[1.,2.,3.],precipitation=[1.,2.,3.],elevation=[1.,2.,3.],
            total_cloud=[.4,.4,.4],lon=[1.,1.,2.],lat=[1.,1.,2.]))
        q=prep(d)
        np.testing.assert_allclose(q.fog_between,[.4,.4,.3])
        np.testing.assert_allclose(q.fog_within,[-.2,.2,0])
        np.testing.assert_allclose(weights(q),[.5,.5,1])
        d.loc[1,"split"]="validation"
        with self.assertRaisesRegex(ValueError,"leakage"):prep(d)
    def test_synthetic(self):
        rng=np.random.default_rng(891)
        n=320;j=np.arange(n)//2
        d=pd.DataFrame(dict(cell_id=[str(i) for i in range(n)],native_id=[str(i) for i in j],
            region=[str(i//20) for i in range(n)],split=np.where(np.arange(n)<160,"discovery","validation"),
            fog=rng.uniform(.15,.85,n//2)[j]+rng.uniform(-.12,.12,n),coverage=1.,
            temperature=rng.normal(size=n),precipitation=rng.normal(size=n),elevation=rng.normal(size=n),
            total_cloud=rng.uniform(size=n),lat=rng.normal(size=n),lon=rng.normal(size=n)))
        s=prep(d);z=(s.fog-.5)*9
        a=np.column_stack([z,-z,.5*z,np.full(n,-2.)]);p=np.exp(a-a.max(axis=1)[:,None]);p/=p.sum(axis=1)[:,None]
        rows=[]
        for i in range(n):
            for name,k in zip(("pos","neg","mid",f"rare{i}"),rng.multinomial(80,p[i])):
                if k:rows.append(dict(station=str(i),sp=name,n=k))
        r=panel(pd.DataFrame(rows),s)
        self.assertEqual(r["status"],"tested",r)
        self.assertTrue(r["total_positive"],r)
        self.assertEqual(r["between_status"],"tested",r)
        self.assertEqual(r["within_status"],"tested",r)
        self.assertTrue(r["within_positive"],r)

if __name__=="__main__":unittest.main()
