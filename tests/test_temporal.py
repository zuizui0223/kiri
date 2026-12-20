import unittest
import numpy as np
from kiri.temporal import LiquidSummary
class Test(unittest.TestCase):
    def test_missing_not_clear(self):
        s=LiquidSummary((2,),(.01,.05))
        for x in ([.02,np.nan],[.08,np.nan],[np.nan,np.nan]):s.update(x)
        r=s.finish()
        np.testing.assert_allclose(r["coverage"],[2/3,0])
        np.testing.assert_allclose(r["mean_lwc"],[.05,np.nan],equal_nan=True)
        np.testing.assert_allclose(r["exceedance_fraction_valid"],[[1,np.nan],[.5,np.nan]],equal_nan=True)
        np.testing.assert_allclose(r["exceedance_lower"],[[2/3,0],[1/3,0]])
        np.testing.assert_allclose(r["exceedance_upper"],[[1,1],[2/3,1]])
    def test_invalid(self):
        s=LiquidSummary((1,))
        with self.assertRaises(ValueError):s.update([-1])
if __name__=="__main__":unittest.main()
