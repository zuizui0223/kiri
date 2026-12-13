import unittest
import pandas as pd
from scripts.uk_pair_capacity_ceiling import capacity
class Ceiling(unittest.TestCase):
    def test_pair_ceiling(self):
        stations=pd.DataFrame([dict(site=f"{s}{i}",station=s) for s in "abcd" for i in (0,1)])
        wide=stations[["site"]].assign(sp="a")
        edges=pd.DataFrame(dict(a=["a","a","b"],b=["b","c","d"],cost=[.1,1.,1.],stable=[True,True,False]))
        x=capacity(wide,stations,edges).iloc[0]
        self.assertEqual(x.unrestricted_pair_ceiling,2)
        self.assertEqual(x.geography_pair_ceiling,2)
        self.assertEqual(x.stable_fog_pair_ceiling,1)
