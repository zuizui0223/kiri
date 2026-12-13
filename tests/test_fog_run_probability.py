import unittest
import numpy as np
from kiri.fog_run_probability import coupling_strength,conditional_coupling,smooth,window_probability,observed_windows
class FogRunProbabilityTest(unittest.TestCase):
    def test_marginal_coupling(self):
        a=np.array([.2,.8,0.,1.]);b=np.array([.6,.1,.5,.3])
        for s in (0.,.5,1.):
            q=conditional_coupling(a,b,s);j=a*q
            self.assertTrue((j<=np.minimum(a,b)+1e-12).all())
            self.assertTrue((j>=np.maximum(0,a+b-1)-1e-12).all())
        self.assertAlmostEqual(coupling_strength(100,20,20,12),.5)
    def test_windows_and_gap(self):
        p=np.array([.2,.3,.4,.5]);q=np.array([.1,.8,.7,.6]);link=[False,True,False,True]
        np.testing.assert_allclose(window_probability(p,q,link,2),[.16,np.nan,.24,np.nan],equal_nan=True)
        np.testing.assert_allclose(window_probability(p,q,link,3),[np.nan]*4,equal_nan=True)
        np.testing.assert_allclose(observed_windows([1,1,1,0],link,[False,True,False,True],2),[1,np.nan,0,np.nan],equal_nan=True)
    def test_unknown_is_not_negative(self):
        np.testing.assert_allclose(observed_windows([1,np.nan,0],[False,True,True],[False,False,False],2),[np.nan]*3,equal_nan=True)
    def test_smoother(self):
        np.testing.assert_allclose(smooth([.2,.8,.1,.3],[False,True,False,True],.5),[.2,.5,.1,.2])
if __name__=="__main__":unittest.main()
