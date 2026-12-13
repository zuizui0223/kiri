import unittest
import numpy as np
from kiri.terrain_height_support import classify,archived_neighbors,mix_neighbors,REASONS

class TestTerrainSupport(unittest.TestCase):
    def test_partition(self):
        h=np.arange(36,dtype=float)*100+10
        v=np.full(36,.2)
        reason,p=classify(h,v,v,v,0.,[-10,5,10,1000,2000,3511])
        self.assertEqual([REASONS[i] for i in reason],["below_model_ground","below_lowest_center","direct_lower18","direct_lower18","direct_added36","above_highest_center"])
        self.assertTrue(np.isnan(p[[0,1,5]]).all())
        h[20:]+=300
        reason,_=classify(h,v,v,v,0.,[2150])
        self.assertEqual(REASONS[reason[0]],"excessive_gap")
        v[1]=np.nan
        reason,_=classify(h,v,v,v,0.,[100])
        self.assertEqual(REASONS[reason[0]],"missing_field")
        reason,_=classify(h,v,v,v,np.nan,[100])
        self.assertEqual(REASONS[reason[0]],"invalid_profile")
    def test_archive_edges(self):
        idx,dist,n=archived_neighbors([0,0,.25,10],[179.75,-180,179.75,0],0)
        self.assertEqual(set(idx),{1,2})
        self.assertEqual(n,8)
        self.assertTrue((dist<30).all())
    def test_mixture(self):
        a=np.array([[.7,.1,.01],[np.nan]*3,[np.nan]*3])
        b=np.array([[.9,.3,.03],[.8,.4,.02],[np.nan]*3])
        v,n,d,s=mix_neighbors([a,b],[10.,20.],3)
        np.testing.assert_allclose(v[0],[.74,.14,.014])
        np.testing.assert_allclose(v[1],b[1])
        np.testing.assert_array_equal(n,[2,1,0])
        np.testing.assert_allclose(d[:2],[12.,20.])
        np.testing.assert_allclose(s[:2],[.02,0.])
        self.assertTrue(np.isnan(v[2]).all())
if __name__=="__main__":unittest.main()
