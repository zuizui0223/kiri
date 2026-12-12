import unittest
import numpy as np
from kiri.era5_physics import physics,fixed_height,A,B,G
class Test(unittest.TestCase):
    def test_mass(self):
        sp=np.array([100000.,np.nan]);t=np.full((18,2),280.);q=np.zeros_like(t)
        l=np.full_like(t,1e-4);i=np.zeros_like(t)
        z=np.broadcast_to(np.linspace(900,10,18)[:,None]*G,t.shape)
        r=physics(sp,t,q,l,i,z)
        dp=100000-(A[0]+B[0]*100000)
        self.assertAlmostEqual(r["partial_lwp_g_m2"][0],1000*1e-4*dp/G)
        self.assertTrue(np.isnan(r["partial_lwp_g_m2"][1]))
        self.assertTrue(np.all(r["gridmean_lwc_g_m3"][:,0]>0))
    def test_missing_mass(self):
        t=np.full((18,1),280.);q=np.zeros_like(t);l=np.zeros_like(t);l[0]=np.nan
        r=physics([100000.],t,q,l,q,np.linspace(900,10,18)[:,None]*G)
        self.assertTrue(np.isnan(r["partial_lwp_g_m2"][0]))
    def test_height(self):
        h=np.array([[300,300],[200,200],[100,100]])
        v=np.array([[3,3],[2,np.nan],[1,1]])
        r=fixed_height(h,v,[50,100,150,250,350])
        np.testing.assert_allclose(r[:,0],[np.nan,1,1.5,2.5,np.nan],equal_nan=True)
        self.assertTrue(np.isnan(r[2,1]))
if __name__=="__main__":unittest.main()
