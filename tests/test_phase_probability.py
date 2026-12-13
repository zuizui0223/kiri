import unittest
import numpy as np
from kiri.phase_probability import fraction_bounds,brier_bounds,gated_fit,gated_eta,gated_calibrate,gated_predict
class Test(unittest.TestCase):
    def test_bounds(self):
        lo,hi=fraction_bounds([10,10],[2,0],[5,0])
        np.testing.assert_allclose(lo,[.2,0]);np.testing.assert_allclose(hi,[.7,1])
        a,b=brier_bounds([.2,.8],[0,0],[1,1])
        self.assertAlmostEqual(a,.04);self.assertAlmostEqual(b,.64)
    def test_gate(self):
        x=np.arange(20)[:,None];c=np.linspace(0,1,20);y=.5*c
        m=gated_fit(x,c,y);a=gated_calibrate(gated_eta(m,x),c,y);p=gated_predict(m,a,x,c)
        self.assertTrue(np.all((p>=0)&(p<=c)));self.assertEqual(p[0],0)
if __name__=="__main__":unittest.main()
