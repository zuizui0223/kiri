import unittest
import numpy as np
import pandas as pd
from kiri.fog_chronic_index import phase_records,screen
class Chronic(unittest.TestCase):
    def test_no_imputed_index(self):
        q=pd.DataFrame(dict(site="a",sp="s",year=[2015,2016,2017,2021,2022,2023],value=[0,1,2,1,2,3]))
        self.assertEqual(len(phase_records(q,"all_ukbms","three_each")),1)
        self.assertEqual(len(phase_records(q,"all_ukbms","complete")),0)
        q.loc[q.year.eq(2022),"value"]=-2
        self.assertEqual(len(phase_records(q,"all_ukbms","three_each")),0)
    def test_synthetic(self):
        rng=np.random.default_rng(812);n=120
        a=rng.normal(size=(n,7))
        d=pd.DataFrame(a,columns=["temperature","log_precip","elevation","lat","lon","log_length","fog_early"])
        d["fog_late"]=d.fog_early*.8;d["early"]=d.fog_early*3;d["late"]=d.fog_late*3
        d["station"]=[str(i) for i in range(n)];d["sp"]="s";d["block"]=[str(i//10) for i in range(n)]
        r=screen(d);self.assertEqual(r["status"],"tested",r);self.assertTrue(r["chronic_index_signal"],r)
if __name__=="__main__":unittest.main()
