import unittest
import numpy as np
import pandas as pd
from scripts.fresh_mountain_point_validation import classify,POINT
class TestFreshPoint(unittest.TestCase):
    def test_classification(self):
        q=pd.DataFrame({"reason18":["direct_bracket","above_highest_center","below_model_ground",None],
            "reason36":["direct_bracket","direct_bracket","below_model_ground",None],
            "slot":pd.date_range("2018-01-01",periods=4,freq="h",tz="UTC"),"ELEVATION":[1600,1700,1800,100]})
        for k in POINT:q[k]=[.5,.1,np.nan,np.nan]
        z=classify(q)
        self.assertEqual(z.point_source.tolist(),["original_lower18","recovered_upper36","unresolved","unresolved"])
        self.assertEqual(z.reason36.iloc[-1],"acquisition_missing")
        self.assertTrue(z.loc[2:,POINT].isna().all().all())
        self.assertEqual(z.elevation_band.iloc[0],"high1500")
    def test_incomplete_point_raises(self):
        q=pd.DataFrame({"reason18":["direct_bracket"],"reason36":["direct_bracket"],"slot":pd.DatetimeIndex(["2018-01-01"],tz="UTC"),"ELEVATION":[1600]})
        for k in POINT:q[k]=np.nan
        with self.assertRaises(ValueError):classify(q)
if __name__=="__main__":unittest.main()
