import unittest
import numpy as np
from calibrate import offset,apply_offset,allowed

class Check(unittest.TestCase):
    def test_monotone(self):
        p=np.array([.02,.04,.9])
        q=apply_offset(p,2.)
        self.assertTrue(np.all(np.diff(q)>0))
        self.assertTrue(np.all(q>p))
    def test_cal_matches_weighted_mean(self):
        p=np.array([.02,.04,.6,.11]); y=np.array([0.,0.,0.,1.]);w=np.array([.2,.2,.1,.5])
        q=apply_offset(p,offset(p,y,w))
        self.assertAlmostEqual(float(w@q),float(w@y),places=10)
    def test_disjoint_masks(self):
        self.assertFalse(allowed('east',2024,'east',2019))
        self.assertFalse(allowed('east',2024,'fuji',2024))
        self.assertTrue(allowed('east',2024,'fuji',2019))

if __name__=='__main__':unittest.main()
