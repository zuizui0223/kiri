import unittest
import numpy as np
from scripts.global_visibility import code,visibility,fog
class Test(unittest.TestCase):
    def test_vis(self):
        self.assertEqual(visibility("000800,1,N,1"),800)
        self.assertTrue(np.isnan(visibility("999999,1,N,1")))
        self.assertTrue(np.isnan(visibility("000800,2,N,1")))
    def test_codes(self):
        self.assertEqual(code("42,1"),42)
        self.assertIsNone(code("42,3"))
        self.assertEqual(fog(500,[45],[]),1)
        self.assertEqual(fog(500,[],[30]),1)
        self.assertTrue(np.isnan(fog(500,[],[42]))) # automated 42=precipitation
        self.assertTrue(np.isnan(fog(500,[41],[])))
        self.assertTrue(np.isnan(fog(1500,[45],[])))
        self.assertEqual(fog(1500,[],[]),0)
if __name__=="__main__":unittest.main()
