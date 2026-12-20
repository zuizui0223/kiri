import unittest
import numpy as np
from kiri.neighbor_height import stencil,distance_km,candidates
class NeighborTest(unittest.TestCase):
    def test_wrapping(self):
        self.assertEqual(len(stencil(1,0,4,8)),9)
        self.assertIn((1,7),stencil(1,0,4,8))
        self.assertEqual(len(stencil(0,0,4,8)),6)
        self.assertLess(distance_km(0,179.9,[0],[-179.9])[0],23.)
    def test_geometry_only(self):
        def r(j,d,g,l,center=False,reason="direct_bracket"):
            return dict(native_i=0,native_j=j,distance_km=d,ground_gpm=g,rh=.8,cover=.5,lwc=l,center=center,reason=reason)
        a=[r(0,0,0,1.,True),r(1,10,0,.01),r(2,20,90,.03),r(3,5,110,.9),r(4,51,99,.9),r(5,5,10,.8,reason="below_model_ground")]
        z=candidates(a,100.)
        self.assertEqual(z["neighbor_count"],2)
        self.assertEqual(z["nearest_lwc"],.01)
        self.assertEqual(z["ground_match_lwc"],.03)
        self.assertAlmostEqual(z["idw_lwc"],.014)
        self.assertTrue(np.isnan(candidates(a[:1],100.)["nearest_lwc"]))
if __name__=="__main__":unittest.main()
