import unittest
import numpy as np
from kiri.cloudnet_signal import signal_reference
class Test(unittest.TestCase):
    def test_separate_sources(self):
        c=[1,3,5,1,1,0,0,0,4,8,1,2]
        d=[7,4,2,8,3,0,9,4,7,1,99,3]
        s=[1,3,3,1,2,0,3,0,1,3,1,1]
        np.testing.assert_allclose(signal_reference(c,d,s),[1,1,1,np.nan,np.nan,0,0,np.nan,0,0,np.nan,np.nan],equal_nan=True)
        np.testing.assert_allclose(signal_reference(c,d,s,strict=True),[1,np.nan,np.nan,np.nan,np.nan,np.nan,0,np.nan,0,np.nan,np.nan,np.nan],equal_nan=True)
if __name__=="__main__":unittest.main()
