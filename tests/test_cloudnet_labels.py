import unittest
import numpy as np
from kiri.cloudnet_labels import liquid_reference,nearest_gates
class Test(unittest.TestCase):
    def test_phase_and_uncertainty(self):
        c=[1,3,5,7,1,0,0,4,4,2,8,1,0,10,np.nan]
        d=[1,3,1,3,8,0,9,3,5,3,1,2,4,3,1]
        expected=[1,1,1,1,np.nan,0,0,0,np.nan,np.nan,0,np.nan,np.nan,0,np.nan]
        np.testing.assert_allclose(liquid_reference(c,d),expected,equal_nan=True)
        self.assertTrue(np.isnan(liquid_reference([0],[0],strict=True)[0]))
    def test_gate(self):
        ix,ok=nearest_gates([100,150,200],[90,100,125,200,201,500])
        np.testing.assert_array_equal(ok,[False,True,True,True,False,False])
if __name__=="__main__":unittest.main()
