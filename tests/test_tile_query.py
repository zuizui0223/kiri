import unittest
import numpy as np
from kiri.tile_query import query
class Test(unittest.TestCase):
    def test_exact_and_gaps(self):
        q=query([0,100,200,600],[0,2,np.nan,8],[-1,0,50,100,150,200,300,600,601,np.nan])
        np.testing.assert_allclose(q,[np.nan,0,1,2,np.nan,np.nan,np.nan,8,np.nan,np.nan],equal_nan=True)
    def test_inverted(self):
        self.assertTrue(np.isnan(query([0,2,1],[1,2,3],[1]))[0])
    def test_large_gap(self):
        self.assertTrue(np.isnan(query([0,300],[1,2],[100]))[0])
if __name__=="__main__":unittest.main()
