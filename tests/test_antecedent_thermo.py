import unittest
import numpy as np
from kiri.antecedent_thermo import wind_speed,oriented,rank_lower
class Test(unittest.TestCase):
    def test_speed(self):
        self.assertAlmostEqual(wind_speed("250,5,N,0046,5"),4.6)
        self.assertEqual(wind_speed("999,9,C,0000,1"),0.)
        self.assertTrue(np.isnan(wind_speed("250,5,N,9999,5")))
        self.assertTrue(np.isnan(wind_speed("250,5,N,0046,3")))
    def test_orientation(self):
        np.testing.assert_equal(oriented([1,1],[3,3],[1,0]),[-2,2])
        np.testing.assert_equal(rank_lower([-1,0,1,np.nan]),[1,.5,0,np.nan])
if __name__=="__main__":unittest.main()
