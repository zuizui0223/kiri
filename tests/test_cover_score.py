import unittest
import numpy as np
from scipy.special import expit,logit
from kiri.cover_score import predict_cover
class Test(unittest.TestCase):
    def test_formula_and_missing(self):
        p={"first":{"mean":0,"scale":1,"coef":1,"intercept":0},"calibration":{"mean":0,"scale":1,"coef":1,"intercept":0}}
        q=predict_cover([0,.2,.5,1,np.nan,-.1,1.1],p)
        np.testing.assert_allclose(q[:4],[1e-6,.2,.5,1-1e-6])
        self.assertTrue(np.isnan(q[4:]).all())
if __name__=="__main__":unittest.main()
