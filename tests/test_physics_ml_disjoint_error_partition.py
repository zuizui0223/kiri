import unittest
import numpy as np
import pandas as pd
from scripts.physics_ml_disjoint_error_partition import partition,matched_reference,HOURS

class DisjointErrorPartitionTest(unittest.TestCase):
    def test_signed_cross_terms(self):
        v=pd.DataFrame(dict(zone=["a","b"],report_mask=[.01,-.01],
            same_hour_model=[.03,.02],calendar=[-.02,.03]))
        r=partition(v,["report_mask","same_hour_model","calendar"])
        self.assertAlmostEqual(r["mse"],np.mean([.02**2,.04**2]))
        self.assertAlmostEqual(r["mse"],sum(r["components"].values()))
        self.assertLess(r["components"]["report_mask__calendar"],0)
    def test_reference_clock_weights(self):
        a=np.full(len(HOURS),np.nan)
        m=(HOURS.month==1)&(HOURS.hour==0)
        n=(HOURS.month==2)&(HOURS.hour==6)
        a[m]=.1;a[n]=.3
        hours=pd.DatetimeIndex(["2017-01-01T00:00:00Z","2017-01-08T00:00:00Z","2017-02-01T06:00:00Z"])
        self.assertAlmostEqual(matched_reference(a,m|n,hours),(.1*2+.3)/3)
        self.assertTrue(np.isnan(matched_reference(a,m,hours)))

if __name__=="__main__":unittest.main()
