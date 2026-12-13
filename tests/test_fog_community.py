import unittest
import numpy as np
import pandas as pd
from kiri.fog_community import station_split,panel,site_loss

class Community(unittest.TestCase):
    def test_split(self):
        a=station_split(pd.DataFrame(dict(lon=[130.3,131.1,132.5,134.1],lat=[32.5]*4)))
        self.assertEqual(a.groupby("region").split.nunique().max(),1)
        self.assertEqual(a.buffer_ok.tolist(),[True,True,True,False])
    def test_site_loss_equalizes_effort(self):
        y=np.array([[10,20],[1000,2000]])
        p=np.array([[.3,.7],[.3,.7]])
        self.assertAlmostEqual(*site_loss(y,p))
    def test_synthetic_community_transfer(self):
        rng=np.random.default_rng(810)
        n=160
        s=pd.DataFrame(dict(station=[str(i) for i in range(n)],
          temperature=rng.normal(size=n),precipitation=rng.normal(size=n),
          elevation=rng.normal(size=n),lat=rng.normal(size=n),lon=rng.normal(size=n),
          fog=rng.uniform(0,1,size=n),region=[f"r{i//10}" for i in range(n)],
          split=np.where(np.arange(n)<80,"discovery","validation")))
        z=(s.fog-.5)*7
        logits=np.column_stack([z,-z,.5*z,np.full(n,-3.)])
        p=np.exp(logits-logits.max(axis=1)[:,None]);p/=p.sum(axis=1)[:,None]
        rows=[]
        for i in range(n):
            for name,k in zip(("pos","neg","mid",f"rare{i}"),rng.multinomial(100,p[i])):
                if k:rows.append(dict(station=str(i),sp=name,n=k))
        r,g=panel(pd.DataFrame(rows),s)
        self.assertEqual(r["status"],"tested",r)
        self.assertTrue(r["community_increment"],r)
        self.assertGreater(r["mean_delta_log_score"],.03)
        self.assertEqual(r["species_contrast_status"],"tested_relative_share")
        a={v["sp"]:v for v in g}
        self.assertGreater(a["pos"]["discovery_log_share_change"],0)
        self.assertLess(a["neg"]["discovery_log_share_change"],0)
    def test_sparse_is_blocked(self):
        s=pd.DataFrame(dict(station=["a"],split=["discovery"]))
        r,_=panel(pd.DataFrame(dict(station=["a"],sp=["x"],n=[2])),s)
        self.assertEqual(r["status"],"blocked")

if __name__=="__main__":unittest.main()
