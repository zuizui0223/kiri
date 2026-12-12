import unittest
import numpy as np
from scripts.japan_fog_multiyear import corr
class Multiyear(unittest.TestCase):
    def test_rank_gate(self):
        self.assertIsNone(corr(np.arange(19),np.arange(19))["rho"])
        self.assertAlmostEqual(corr(np.arange(20),np.arange(20))["rho"],1)
        self.assertIsNone(corr(np.zeros(20),np.arange(20))["rho"])
if __name__=="__main__":unittest.main()
