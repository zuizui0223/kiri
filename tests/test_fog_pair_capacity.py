import unittest
import pandas as pd
from kiri.fog_pair_capacity import matching,species_support
class Capacity(unittest.TestCase):
    def test_matching_cardinality(self):
        e=pd.DataFrame(dict(a=["a","a","b"],b=["b","c","d"],cost=[.1,1.,1.]))
        m=matching(e)
        self.assertEqual(len(m),2)
        self.assertEqual(set(zip(m.a,m.b)),{("a","c"),("b","d")})
    def test_ceiling(self):
        e=pd.DataFrame(dict(a=["a","a","b"],b=["b","c","d"],cost=[.1,1.,1.],stable=[True,True,False]))
        s=pd.DataFrame([dict(site=x+str(i),station=x) for x in "abcd" for i in (0,1)])
        w=s[["site"]].assign(sp="species")
        v=species_support(w,s,e,e.iloc[:1])
        self.assertEqual(v.maximum_disjoint_climate_pairs.iloc[0],2)
        self.assertEqual(v.maximum_disjoint_stable_pairs.iloc[0],1)
        self.assertEqual(v.fixed_supported_pairs.iloc[0],1)
if __name__=="__main__":unittest.main()
