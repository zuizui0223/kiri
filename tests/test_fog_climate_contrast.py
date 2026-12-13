import unittest
import numpy as np
import pandas as pd
from kiri.fog_climate_contrast import pairs,evaluate,summary
class Contrast(unittest.TestCase):
    def test_fog_blind_matching_and_orientation(self):
        s=pd.DataFrame(dict(station=["a","b","c","d"],study_region="x",lat=[40,40.3,42,42.3],lon=-121.,
            temperature=[12,12.5,20,20.1],precipitation=[1000,1100,2000,2100],
            elevation=[100,120,300,320],precip_seasonality=50.,precip_driest_quarter=100.,
            **{"2021":[.01,.02,.04,.01],"2022":[.01,.02,.04,.01],
               "2023":[.01,.03,.02,.01],"2024":[.01,.03,.02,.01]}))
        p=pairs(s)
        self.assertEqual(len(p),2)
        t=s.copy();t["2021"]=t["2021"].iloc[::-1].to_numpy()
        pd.testing.assert_frame_equal(p,pairs(t))
        d=evaluate(s,p);r=summary(d)
        self.assertEqual(r["same_direction"],2)
        self.assertEqual(r["early_strong"],2)
        self.assertEqual(r["all_nonzero"]["fraction"],1)
        t.loc[t.station.eq("b"),"precip_seasonality"]=90.
        self.assertEqual(len(pairs(t,True)),1)
if __name__=="__main__":unittest.main()
