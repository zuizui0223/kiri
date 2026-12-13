import unittest
import numpy as np
import pandas as pd
from kiri.fog_longitudinal import TRANSITIONS,support,center
from kiri.fog_longitudinal_anomaly import screen_anomaly
from kiri.fog_longitudinal_geo import audit,fold

class GeoAudit(unittest.TestCase):
    def data(self):
        rng=np.random.default_rng(177)
        x=rng.normal(size=(72,3))
        rows=[]
        for y in TRANSITIONS:
            z=x*(1. if y<2021 else .55)
            for i in range(len(x)):
                rows.append(dict(sp="s",station=str(i),block=str(i//6),year=y,dt=z[i,0],dr=z[i,1],df=z[i,2],y=2*z[i,2]+.1*z[i,0]))
        return pd.DataFrame(rows)
    def test_synthetic(self):
        q=self.data()
        r=screen_anomaly(q)
        self.assertTrue(r["longitudinal_anomaly_signal"],r)
        t=audit(q,r)
        self.assertEqual(t["status"],"tested",t)
        self.assertTrue(t["frozen_signal_retained"],t)
    def test_heldout_block_excluded(self):
        a,b,_,_=support(self.data());b=center(b)
        t,_=fold(a,b,"0")
        a.loc[a.block.eq("0"),"y"]+=10000
        tt,_=fold(a,b,"0")
        self.assertTrue(np.allclose(t[["p0","p1"]],tt[["p0","p1"]]))
if __name__=="__main__":unittest.main()
