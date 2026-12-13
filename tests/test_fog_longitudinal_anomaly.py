import unittest
import numpy as np
import pandas as pd
from kiri.fog_longitudinal import TRANSITIONS,screen
from kiri.fog_longitudinal_anomaly import screen_anomaly

class Anomaly(unittest.TestCase):
    def test_shifted_year_mean_not_relative_extrapolation(self):
        rng=np.random.default_rng(83);n=48
        x=rng.normal(size=(n,3))
        rows=[]
        for yr in TRANSITIONS:
            z=x.copy() if yr<2021 else x*.8
            for i in range(n):
                # Large common temperature shift and biological year shift,
                # but within-year anomalies remain in discovery support.
                rows.append(dict(sp="s",station=str(i),block=str(i//4),year=yr,
                    dt=z[i,0]+(10 if yr==2022 else 0),dr=z[i,1],df=z[i,2],
                    y=2*z[i,2]+.1*z[i,0]+(5 if yr>=2022 else 0)))
        q=pd.DataFrame(rows)
        self.assertEqual(screen(q)["reason"],"insufficient_temporal_overlap")
        r=screen_anomaly(q)
        self.assertEqual(r["status"],"tested",r)
        self.assertTrue(r["longitudinal_anomaly_signal"],r)
        self.assertEqual(r["raw_overlap_by_year"]["2022"],0)
        self.assertEqual(r["anomaly_overlap_by_year"]["2022"],1)
    def test_relative_range_failure_retained(self):
        rng=np.random.default_rng(84);rows=[]
        x=rng.normal(size=(48,3))
        for yr in TRANSITIONS:
            z=x*(100 if yr==2022 else 1)
            for i in range(len(x)):
                rows.append(dict(sp="s",station=str(i),block=str(i//4),year=yr,
                    dt=z[i,0],dr=z[i,1],df=z[i,2],y=z[i,2]))
        self.assertEqual(screen_anomaly(pd.DataFrame(rows))["reason"],"insufficient_anomaly_overlap")
if __name__=="__main__":unittest.main()
