import unittest
import numpy as np
import pandas as pd
from kiri.fog_monitoring import bng_precision,station_join,complete_indices,compare
from kiri.fog_paired_biology import oriented_pairs

class Monitoring(unittest.TestCase):
    def test_precision(self):
        self.assertAlmostEqual(bng_precision("SU 123 456"),141.421356,places=5)
        self.assertTrue(np.isnan(bng_precision("unknown")))
        self.assertGreater(bng_precision("SU1234"),500)
    def test_missing_and_negative_not_zero(self):
        d=pd.DataFrame(dict(site=["a"]*4+["b"]*4+["c"]*4,sp="s",year=[2021,2022,2023,2024]*3,
            value=[0,1,2,3,1,-1,2,3,1,2,3,np.nan]))
        q=complete_indices(d)
        self.assertEqual(q.site.tolist(),["a"])
        self.assertEqual(q[2021].iloc[0],0)
    def test_nearest_before_support(self):
        s=pd.DataFrame(dict(site=["x"],lat=[51.0],lon=[-.01],elevation=[30.],uncertainty=[20.]))
        w=pd.DataFrame(dict(station=["a","b"],lat=[51.,51.05],lon=[0.,0.],elevation=30.,complete_weather=[False,True]))
        q=station_join(s,w,10000)
        self.assertEqual(q.station.iloc[0],"a")
        self.assertEqual(q.reason.iloc[0],"weather_incomplete")
    def test_pair_temporal(self):
        sites=[];rows=[];p=[]
        for j in range(6):
            p.append(dict(a=f"h{j}",b=f"l{j}",early_difference=.01,late_difference=.02))
            for st,v in [(f"h{j}",10),(f"l{j}",1)]:
                for i in range(2):
                    site=st+str(i);sites.append(dict(site=site,station=st,length=1000))
                    rows.append(dict(site=site,sp="s",**{str(y):v for y in range(2021,2025)}))
        w=pd.DataFrame(rows).rename(columns={str(y):y for y in range(2021,2025)})
        r=compare(w,pd.DataFrame(sites),oriented_pairs(pd.DataFrame(p)))
        self.assertTrue(r.replicated_index_contrast.iloc[0])
if __name__=="__main__":unittest.main()
