import unittest
import numpy as np
from kiri.era5_physics import physics,G
from kiri.extended_profile import physics36,query_with_reason,A36,B36
class Test(unittest.TestCase):
    def test_coefficients_and_overlap(self):
        self.assertEqual(len(A36),37);self.assertEqual(len(B36),37)
        p=np.array([100000.,70000.])
        t=np.full((36,2),280.);q=np.full_like(t,.005);l=np.full_like(t,1e-5);i=np.zeros_like(t)
        z=np.broadcast_to(np.linspace(3500,10,36)[:,None]*G,t.shape)
        a=physics36(p,t,q,l,i,z);b=physics(p,t[-18:],q[-18:],l[-18:],i[-18:],z[-18:])
        np.testing.assert_allclose(a["gridmean_lwc_g_m3"][-18:],b["gridmean_lwc_g_m3"])
        self.assertTrue(np.all(a["partial_lwp_g_m2"]>b["partial_lwp_g_m2"]))
        self.assertTrue(np.all(a["approx_model_ground_gpm"]<10))
    def test_support(self):
        direct,r,proxy=query_with_reason([100,200,600],[1,2,4],90,[80,90,99,100,150,300,600,700,np.nan])
        np.testing.assert_array_equal(r,[1,2,2,0,0,4,0,3,5])
        self.assertTrue(np.isnan(direct[1]));self.assertEqual(proxy[1],1)
        self.assertTrue(np.isnan(proxy[0]));self.assertTrue(np.isnan(proxy[5]))
if __name__=="__main__":unittest.main()
