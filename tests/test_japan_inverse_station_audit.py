import unittest
import numpy as np
import pandas as pd
from scripts.japan_inverse_station_audit import ANNUAL,SPARSE,rate,corr
class Audit(unittest.TestCase):
    def test_calendar_denominator(self):
        self.assertEqual(len(ANNUAL),1464)
        self.assertEqual(len(SPARSE),48)
        y=pd.Series(0.,index=ANNUAL)
        y.iloc[0]=1
        a=rate(y,ANNUAL)
        self.assertAlmostEqual(a["rate"],1/1464)
        y=y[y.index.hour!=0]
        b=rate(y,ANNUAL)
        self.assertIsNone(b["rate"])
        self.assertEqual(b["min_stratum_coverage"],0)
        self.assertAlmostEqual(b["upper"],.25)
    def test_no_rank_when_support_missing(self):
        self.assertIsNone(corr(np.arange(12),np.arange(12))["rho"])
        self.assertAlmostEqual(corr(np.arange(30),np.arange(30))["rho"],1)
if __name__=="__main__":unittest.main()
