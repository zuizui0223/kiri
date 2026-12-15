import unittest
import numpy as np
from scripts.mountain_flux import normal,gradient,overlap
class TestFlux(unittest.TestCase):
    def test_faces(self):
        self.assertEqual(normal(1,2,0,0),0)
        self.assertEqual(normal(-1,0,1,0),0)
        self.assertAlmostEqual(normal(0,-2,0,-1),np.sqrt(2))
        self.assertAlmostEqual(normal(1,0,1,0),1/np.sqrt(2))
    def test_plane(self):
        r,c=np.indices((11,11));z=c*10-r*20
        for k in [1,3,5]:
            x,y=gradient(z,np.array([5]),np.array([5]),10.,10.,k)
            self.assertEqual(x[0],1)
            self.assertEqual(y[0],2)
    def test_overlap(self):
        x=np.arange(20);w=np.ones(20)
        self.assertEqual(overlap(x,x,w),1)
        self.assertEqual(overlap(x,-x,w),0)
    def test_bound(self):
        u,v,x,y=np.random.default_rng(7).normal(size=(4,1000))
        self.assertTrue((normal(u,v,x,y)<=np.hypot(u,v)).all())
