import unittest
import numpy as np
import pandas as pd
from kiri.fog_candidate_transfer import evaluate
class Transfer(unittest.TestCase):
    def test_frozen_direction(self):
        rng=np.random.default_rng(43);n=180
        s=pd.DataFrame(dict(station=[str(i) for i in range(n)],temperature=rng.normal(size=n),
            precipitation=rng.normal(size=n),elevation=rng.normal(size=n),lat=rng.normal(size=n),
            lon=rng.normal(size=n),fog_2024=rng.uniform(0,1,n),
            region=[str(i//10) for i in range(n)],split=np.where(np.arange(n)<90,"discovery","validation")))
        p=1/(1+np.exp(-8*(s.fog_2024-.5)))
        f=rng.binomial(100,p)
        q=pd.concat([s[["station"]].assign(sp="f",n=f),s[["station"]].assign(sp="o",n=100-f)])
        c=pd.DataFrame(dict(sp=["f","unobserved"],species_name=["f","u"],original_direction=[1,1]))
        r=evaluate(q[q.n>0],s,c,["fog_2024"]).set_index("sp")
        self.assertEqual(r.loc["f","status"],"tested")
        self.assertTrue(r.loc["f","all_exposures_direction_and_prediction"])
        self.assertEqual(r.loc["unobserved","reason"],"insufficient_focal_species_support")
    def test_no_sites(self):
        c=pd.DataFrame(dict(sp=["f"],species_name=["f"],original_direction=[1]))
        q=pd.DataFrame(columns=["station","sp","n"])
        s=pd.DataFrame(columns=["station","region","split","temperature","precipitation","elevation","lat","lon","fog_2024"],dtype=float)
        s["station"]=s.station.astype(str)
        r=evaluate(q,s,c,["fog_2024"])
        self.assertEqual(r.iloc[0].reason,"insufficient_station_support")
if __name__=="__main__":unittest.main()
