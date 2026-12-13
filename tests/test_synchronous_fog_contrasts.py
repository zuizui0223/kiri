import unittest
import numpy as np
import pandas as pd
from kiri.synchronous_fog_contrasts import measure,day_masks,matched_bins,calibrate,decision,HOURS,WEIGHTS
class SynchronousContrastTest(unittest.TestCase):
    def test_constant_and_guard(self):
        t=np.arange(HOURS)*60.
        a,b=measure(np.ones(HOURS),t,np.zeros(HOURS),t)
        self.assertTrue(a["gate"] and b["gate"])
        self.assertAlmostEqual(a["delta"],1.);self.assertAlmostEqual(b["delta"],1.)
        m,n=day_masks();self.assertFalse(np.any(m&n));self.assertGreater((~(m|n)).sum(),60)
        self.assertAlmostEqual(WEIGHTS.sum(),1.)
    def test_missing_and_time(self):
        t=np.arange(HOURS)*60.
        a,b=measure(np.ones(HOURS),t,np.zeros(HOURS),t+21)
        self.assertFalse(a["gate"]);self.assertEqual(a["known_slots"],0)
        x=np.zeros(HOURS);x[:31*24]=np.nan
        a,b=measure(x,t,np.zeros(HOURS),t)
        self.assertFalse(a["gate"]);self.assertIsNone(a["delta"])
        np.testing.assert_array_equal(decision([np.nan],[np.nan],2.5),[0])
    def test_calibration_and_order(self):
        rows=[]
        for i in range(40):
            for j in range(i+1,40):
                rows.append(dict(station_a=str(i),station_b=str(j),block_a=str(i),block_b=str(j),sample_gate=True,reference_gate=True,sample_delta=.01,reference_delta=.005,sample_scale=.002))
        r=calibrate(pd.DataFrame(rows));self.assertTrue(r["gate"]);self.assertAlmostEqual(r["quantiles"]["0.95"],2.5)
        np.testing.assert_array_equal(decision([.02,.001,-.02],[.002]*3,2.5),[1,0,-1])
if __name__=="__main__":unittest.main()
