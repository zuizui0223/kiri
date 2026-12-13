import unittest
import numpy as np
from kiri.height_lookup import select_heights,summarize_profile
class Test(unittest.TestCase):
    def test_lookup(self):
        z,ix=select_heights([.2,4,5,9.9,-3],5)
        np.testing.assert_allclose(z[ix],[0,5,5,10,-5])
    def test_unsupported_slots(self):
        h=np.array([[300,200,100],[300,200,100],[np.nan,200,100]])
        v=np.array([[.1,.01,0],[.05,.02,0],[.05,.02,0]])
        r=summarize_profile(h,v,[90,90,90],[50,100,150,300],(.001,.01,.05))
        np.testing.assert_allclose(r["coverage"],[0,2/3,2/3,2/3])
        np.testing.assert_allclose(r["exceedance_lower"][0],[0,0,2/3,2/3])
        self.assertTrue(np.isnan(r["mean_lwc"][0]))
    def test_ground(self):
        r=summarize_profile([[200,100]],[[1,1]],[np.nan],[150])
        self.assertEqual(r["coverage"][0],0)
if __name__=="__main__":unittest.main()
