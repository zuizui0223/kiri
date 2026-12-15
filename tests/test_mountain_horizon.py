import unittest
import numpy as np
from scripts.mountain_horizon import skyline,source_sector
class TestHorizon(unittest.TestCase):
    def test_source(self):
        np.testing.assert_array_equal(source_sector(np.array([0,-1,0,1]),np.array([-1,0,1,0]),32),[0,8,16,24])
    def test_ridge(self):
        z=np.zeros((125,125));z[42,:]=400
        sky=skyline(z,np.array([62]),np.array([62]),100,100)
        np.testing.assert_allclose(sky[:,0,0],[0,np.degrees(np.arctan(.2)),np.degrees(np.arctan(.2))])
        self.assertFalse(sky[:,16,0].any())
