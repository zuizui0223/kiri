import unittest
import numpy as np
import pandas as pd
from kiri.point_score_raster import point_fields,score_cached,Accumulator
from kiri.extended_contact import POINT
from scripts.weather_only_transfer import fit,predict
class TestPointRaster(unittest.TestCase):
    def test_support_and_bounds(self):
        h=np.array([10.,100.,400.]);q=np.array([.1,.2,.3])
        v=point_fields(h,q,q,q,0.,[-1.,55.,250.,400.,401.])
        self.assertTrue(np.isnan(v[[0,2,4]]).all())
        np.testing.assert_allclose(v[1],.15)
        a=Accumulator(5);p=np.where(np.isfinite(v).all(axis=1),.2,np.nan)
        a.update(v,p);a.update(np.full((5,3),np.nan),np.full(5,np.nan))
        z=a.bands()
        np.testing.assert_allclose(z["direct_coverage"],[0,.5,0,.5,0])
        np.testing.assert_allclose(z["score_lower"],[0,.1,0,.1,0])
        np.testing.assert_allclose(z["score_upper"],[1,.6,1,.6,1])
    def test_exact_bin_cache(self):
        rng=np.random.default_rng(12);x=rng.random((500,3))
        d=pd.DataFrame(x,columns=POINT);d["fog"]=(x[:,0]+x[:,1]>1).astype(int)
        obj=fit(d.iloc[:350],d.iloc[350:],POINT)
        v=np.repeat(x,3,axis=0);p,n,e=score_cached(obj,v)
        np.testing.assert_allclose(p,predict(obj,pd.DataFrame(v,columns=POINT)),rtol=0,atol=1e-12)
        self.assertLess(n,len(v));self.assertLessEqual(e,1e-12)
if __name__=="__main__":unittest.main()
