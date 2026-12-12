import unittest
import numpy as np
from kiri.height_sweep import summarize_sweep
from kiri.height_lookup import summarize_profile
class Test(unittest.TestCase):
    def check(self,h,v,g,z,th=(.001,.01,.05)):
        a=summarize_sweep(h,v,g,z,th);b=summarize_profile(h,v,g,z,th)
        for k in ("valid_slots","coverage","exceedance_fraction_valid","exceedance_lower","exceedance_upper"):
            np.testing.assert_allclose(a[k],b[k],rtol=0,atol=0,equal_nan=True)
        np.testing.assert_allclose(a["mean_lwc"],b["mean_lwc"],rtol=2e-6,atol=1e-8,equal_nan=True)
    def test_boundaries(self):
        self.check([[600,200,100],[400,200,100],[400,200,100]],
            [[.04,.02,0],[.01,np.nan,.05],[.01,.01,.01]],[90,90,np.nan],
            np.array([0,99,100,100.01,150,199.999,200,201,399,400,600,601]))
    def test_threshold_float32(self):
        self.check([[200,100],[200,100]],[[.001,.05],[.05,.001]],[90,90],
            np.unique(np.r_[np.linspace(90,210,2001),100,200]),(.001,.01,.05))
    def test_random(self):
        rng=np.random.default_rng(41)
        h=np.cumsum(rng.uniform(8,300,(60,12)),axis=1)[:,::-1]
        v=rng.uniform(0,.12,h.shape);v[rng.random(v.shape)<.12]=np.nan
        g=h[:,-1]-10;g[3]=np.nan
        z=np.unique(np.r_[np.linspace(0,3000,5001),h.ravel()])
        self.check(h,v,g,z)
if __name__=="__main__":unittest.main()
