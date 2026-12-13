import unittest
import numpy as np
from kiri.vertical import adjacent_interpolate
class Test(unittest.TestCase):
    def test_bounds_and_gap(self):
        r=adjacent_interpolate([0,100,200,400],[0,1,np.nan,4],[-1,0,50,150,300,400,401])
        np.testing.assert_allclose(r,[np.nan,0,.5,np.nan,np.nan,4,np.nan],equal_nan=True)
    def test_large_gap(self):
        self.assertTrue(np.isnan(adjacent_interpolate([0,2000],[0,1],[1000])[0]))
    def test_inversion(self):
        with self.assertRaises(ValueError):adjacent_interpolate([0,100,50],[0,1,2],[50])
if __name__=="__main__":unittest.main()
