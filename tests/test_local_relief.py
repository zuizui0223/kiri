import unittest
import numpy as np
from kiri.local_relief import offsets,summarize,concordance
class TestLocalRelief(unittest.TestCase):
    def test_flat(self):
        _,_,r=offsets();q=summarize(np.full(len(r),50.),r,50.)
        self.assertEqual(q["tpi_3000m"],0)
        self.assertEqual(q["percentile_5000m"],.5)
    def test_missing(self):
        _,_,r=offsets();v=np.full(len(r),np.nan);q=summarize(v,r,0.)
        self.assertTrue(np.isnan(q["tpi_1000m"]))
    def test_rank(self):
        np.testing.assert_equal(concordance([-20,20,0,-20],[1,0,1,0]),[1,1,.5,0])
if __name__=="__main__":unittest.main()
