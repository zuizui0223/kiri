import unittest
import numpy as np
import pandas as pd
from kiri.fog_longitudinal import consecutive,screen,TRANSITIONS
from kiri.npms_longitudinal import annual_visits,visit_pairs,cover_differences
class Longitudinal(unittest.TestCase):
    def test_no_bridge_or_imputation(self):
        q=pd.DataFrame(dict(site="s",sp="a",year=[2019,2020,2021,2022,2024],value=[0,2,3,4,1]))
        d=consecutive(q,["site","sp"])
        self.assertEqual(d.year.tolist(),[2020,2022])
        self.assertAlmostEqual(d.delta.iloc[0],np.log(3))
    def test_temporal_signal(self):
        rng=np.random.default_rng(72);n=36
        x=rng.normal(size=(n,3))
        rows=[]
        for y in TRANSITIONS:
            z=x*(1 if y<2021 else .8)
            for i in range(n):
                rows.append(dict(sp="s",station=str(i),block=str(i//4),year=y,
                    dt=z[i,0],dr=z[i,1],df=z[i,2],y=2*z[i,2]+.1*z[i,0]))
        r=screen(pd.DataFrame(rows))
        self.assertEqual(r["status"],"tested",r)
        self.assertTrue(r["longitudinal_relative_signal"],r)
    def test_npms_pairs(self):
        s=pd.DataFrame([dict(id=str(y),location_id="a",station="s",monad="SU1234",survey_id="154",date_start=f"01/06/{y}",created_by_id="r") for y in [2019,2020,2021,2022,2024]])
        a=pd.DataFrame(dict(sample_id=s.id,caption="NPMS Habitat",text_value="woodland"))
        v=annual_visits(s,a);p=visit_pairs(v)
        self.assertEqual(p.year.tolist(),[2020,2022])
        o=pd.DataFrame([dict(sample_id=str(y),taxonversionkey="a",domin="2",record_status="V") for y in [2019,2020,2021]])
        dom=pd.DataFrame(dict(domin=["2"],midPoint=["5"]))
        d,_=cover_differences(p,o,dom,True)
        self.assertEqual(d.year.tolist(),[2020])
if __name__=="__main__":unittest.main()
