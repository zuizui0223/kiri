import unittest
import numpy as np
from kiri.cloudnet_bits import reference
class Test(unittest.TestCase):
    def test_source_bits(self):
        # liquid + lidar; liquid + radar only; liquid with lidar despite attenuation;
        # clear molecular; attenuated blank; aerosol with lidar; missing; radar clutter.
        c=[1,1,1,0,0,16,np.nan,1,3,0]
        q=[2,1,18,10,16,2,0,6,3,0]
        np.testing.assert_allclose(reference(c,q),[1,np.nan,1,0,np.nan,0,np.nan,np.nan,1,0],equal_nan=True)
        np.testing.assert_allclose(reference(c,q,True),[np.nan,np.nan,np.nan,0,np.nan,0,np.nan,np.nan,1,np.nan],equal_nan=True)
if __name__=="__main__":unittest.main()
