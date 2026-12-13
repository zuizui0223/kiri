import unittest
import numpy as np
from kiri.calendar_pair_contrast import calibrate_pairs,contrast,coverage
class CalendarPairContrastTest(unittest.TestCase):
    def test_pair_calibration_and_gate(self):
        k=np.arange(40)%10;n=np.full(40,100)
        b=np.repeat(np.arange(20),2)
        r=calibrate_pairs(k,n,k/n,b)
        self.assertTrue(r["gate"]);self.assertEqual(r["block_pairs"],190)
        self.assertGreaterEqual(r["quantiles"]["0.95"],r["quantiles"]["0.9"])
        self.assertFalse(calibrate_pairs(k[:10],n[:10],k[:10]/n[:10],b[:10])["gate"])
    def test_sign_and_ties(self):
        k=np.array([0,0,50]);n=np.array([100,1000,100])
        i,j=np.triu_indices(3,1)
        lo,hi,o=contrast(k,n,i,j,.1)
        np.testing.assert_array_equal(o,[0,-1,-1])
        self.assertTrue(np.all(lo<=hi))
    def test_coverage(self):
        k=np.array([0,3,8]);n=np.array([10]*3);i,j=np.triu_indices(3,1)
        lo,hi,o=contrast(k,n,i,j,100.)
        self.assertEqual(coverage(k/n,i,j,lo,hi)["coverage"],1.)
if __name__=="__main__":unittest.main()
