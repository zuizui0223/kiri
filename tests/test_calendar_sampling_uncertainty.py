import unittest
import numpy as np
from kiri.calendar_sampling_uncertainty import calibrate,calibrated_interval,binomial_interval,error_score,interval_stats
class CalendarSamplingUncertaintyTest(unittest.TestCase):
    def test_bounds_and_zero(self):
        k=np.array([0,5,10]);n=np.array([10,10,10])
        for lo,hi in (binomial_interval(k,n),calibrated_interval(k,n,1.)):
            self.assertTrue(np.all((lo>=0)&(hi<=1)&(lo<=hi)))
            self.assertGreater(hi[0],0)
        self.assertEqual(binomial_interval(k,n)[0][0],0.)
    def test_block_calibration(self):
        n=np.full(40,100.);k=np.zeros(40);y=np.linspace(0,.1,40);b=np.repeat(np.arange(20),2)
        r=calibrate(k,n,y,b)
        self.assertTrue(r["gate"])
        scores=error_score(k,n,y).reshape(20,2).max(axis=1)
        self.assertAlmostEqual(r["q"],np.sort(scores)[r["order_statistic"]-1])
        self.assertFalse(calibrate(k[:10],n[:10],y[:10],b[:10])["gate"])
    def test_coverage(self):
        s=interval_stats([0,.5,1],[0,.2,.4],[.1,.8,.9],["a","b","c"])
        self.assertAlmostEqual(s["coverage"],2/3)
        self.assertEqual(s["above"],1)
if __name__=="__main__":unittest.main()
