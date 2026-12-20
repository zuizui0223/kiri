import unittest
import pandas as pd
import numpy as np
from scripts.fog_pair_climate_recurrence import make_plan,annotate,summarize
class PairClimateRecurrenceTest(unittest.TestCase):
    def test_calendar(self):
        s=pd.DataFrame({"id":["a","b"],"LAT":[30.,31.],"LON":[140.,140.],"ELEV(M)":[100.,100.],"block":["x","y"],"zone":["z","z"]})
        q=make_plan(s,2018);r=make_plan(s,2019)
        self.assertEqual(len(q),2304);self.assertEqual(int(q.hour_in_window.ge(3).sum()),2160)
        self.assertTrue(q.slot.dt.year.eq(2018).all())
        np.testing.assert_array_equal(q.slot.dt.strftime("%m-%d %H"),r.slot.dt.strftime("%m-%d %H"))
    def test_joint_missing_not_match(self):
        q=pd.DataFrame({"station_a":["a","a"],"station_b":["b","b"],"year":[2018,2019],"caliper":["primary"]*2,"method":["cal95"]*2,"direction":[1,1],"full_gate":[True,True],"full_delta":[.02,.02]})
        d=pd.DataFrame({"station_a":["a"],"station_b":["b"],"year":[2018],"climate":[.4],"km":[100.],"height":[10.],"same_zone":[True]})
        a=annotate(q,d);r=summarize(a)["primary__cal95"]
        self.assertEqual(r["both_years_same_direction"],1)
        self.assertEqual(r["both_years_matched_same_direction"],0)
        self.assertEqual(r["both_years_climate_available"],0)
if __name__=="__main__":unittest.main()
