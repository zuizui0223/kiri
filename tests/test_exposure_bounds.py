import unittest
import numpy as np
import pandas as pd
from kiri.exposure_bounds import summarize_stations,compare_ranks,summarize
class ExposureBoundsTest(unittest.TestCase):
    def test_missing_not_zero(self):
        d=pd.DataFrame(dict(STATION=["a"]*4,slot=range(4),fog=[1,0,np.nan,np.nan],
           p=[.8,.1,.2,np.nan],supported=[True,False,True,False]))
        s=summarize_stations(d).iloc[0]
        self.assertEqual(s.n_supported,2);self.assertEqual(s.n_known,2)
        self.assertAlmostEqual(s.score_lower,.25);self.assertAlmostEqual(s.score_upper,.75)
        self.assertAlmostEqual(s.observed_lower,.25);self.assertAlmostEqual(s.observed_upper,.75)
        self.assertAlmostEqual(s.score_supported_mean,.5)
    def test_complete_and_unknown(self):
        d=pd.DataFrame(dict(STATION=["a","b","c"],slot=[1]*3,fog=[1,0,np.nan],
           p=[.9,.1,np.nan],supported=[True,True,False]))
        s=summarize_stations(d);r=compare_ranks(s)
        self.assertEqual(r["site_pairs"],3)
        self.assertEqual(r["score_order_identified"],1)
        self.assertEqual(r["joint_order_identified"],1)
        self.assertEqual(r["joint_concordance"],1.)
        self.assertEqual(summarize(s)["stations_no_supported_score"],1)
    def test_bad_supported_probability(self):
        d=pd.DataFrame(dict(STATION=["a"],slot=[1],fog=[0],p=[np.nan],supported=[True]))
        with self.assertRaises(ValueError):summarize_stations(d)
if __name__=="__main__":unittest.main()
