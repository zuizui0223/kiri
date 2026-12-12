import unittest
import numpy as np
import pandas as pd
from kiri.environmental_support import FEATURES,fit_scaler,embed,block_distances,thresholds
class EnvironmentalSupportTest(unittest.TestCase):
    def test_distinct_blocks(self):
        a=np.array([[0.],[.1],[1.],[3.],[8.]])
        x=["a","a","b","c","d"]
        np.testing.assert_allclose(block_distances(a,x,[[0.],[0.]],["a","z"],k=3),[8.,3.])
    def test_missing_and_tail(self):
        d=pd.DataFrame({f:[0.,1.,2.] for f in FEATURES})
        p=fit_scaler(d)
        a=d.iloc[:1].copy();b=a.copy();b["surface_t_K"]=100.
        c=a.copy();c["surface_t_K"]=np.nan
        x=embed(a,p);y=embed(b,p);z=embed(c,p)
        self.assertGreater(np.linalg.norm(y-x),np.linalg.norm(z-x))
        self.assertGreater(np.linalg.norm(z-x),0)
        self.assertEqual(fit_scaler(d),p)
    def test_threshold(self):
        q=thresholds(np.arange(101.))
        self.assertEqual(q,{"q90":90.,"q95":95.,"q99":99.})
if __name__=="__main__":unittest.main()
