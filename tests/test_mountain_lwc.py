import unittest
import numpy as np
from scripts.mountain_lwc import density,top_share

class Air(unittest.TestCase):
    def test_known(self):
        pv=np.array([[0,0,0],[.6,.8,1.]])
        rho=density([[300,300]],[[0,.01]],[100000],pv)
        np.testing.assert_allclose(rho,[[70000/(287.05*300),90000/(287.05*300*1.006077)]])
        self.assertAlmostEqual(.0001*1000*rho[0,1],.10388,places=4)
    def test_invalid(self):
        for pv in [[[0,0],[1,.9]],[[0,0],[.9,.9]]]:
            with self.assertRaises(ValueError):density([[290]],[[0]],[101000],pv)
    def test_fraction(self):
        x=np.array([1,2,2,3]);w=np.array([5,2,2,1])
        np.testing.assert_allclose(top_share(x,w),[0,.25,.25,1])
