import unittest
import numpy as np
import pandas as pd
from kiri.era5_transition_calendar import calendar,planned_queries,add_lag_features
class Era5TransitionCalendarTest(unittest.TestCase):
    def test_windows(self):
        d=calendar()
        self.assertEqual(len(d),1440);self.assertFalse(d.slot.duplicated().any())
        self.assertEqual(d.window.nunique(),30)
        self.assertTrue(d.groupby("window").size().eq(48).all())
        self.assertTrue(d.groupby("role").size().eq(480).all())
        self.assertEqual(d.groupby("window").role.nunique().max(),1)
    def test_label_free_station_split(self):
        p=pd.DataFrame(dict(id=["a","b"],LON=[-90.,-80.],LAT=[40.,40.],elevation_m=[10.,20.],block=["a","b"],heldout_block=[False,True]))
        q=planned_queries(p)
        self.assertEqual(len(q),1440)
        self.assertNotIn("fog",q)
        self.assertTrue(q[q.STATION.eq("b")].role.eq("test").all())
        self.assertFalse(q[q.STATION.eq("a")].role.eq("test").any())
    def test_lags_no_cross_window_or_gap(self):
        q=pd.DataFrame(dict(STATION=["a"]*5,slot=pd.to_datetime(["2021-01-01T00:00Z","2021-01-01T01:00Z","2021-01-01T03:00Z","2021-01-01T04:00Z","2021-01-01T05:00Z"]),window=["a","a","a","b","b"],LONGITUDE=[0.]*5,LATITUDE=[0.]*5,t_K=np.arange(5)+270.,td_K=np.arange(5)+269.,depression_K=[1.]*5,wind_ms=[2.]*5))
        z=add_lag_features(q)
        self.assertEqual(z.t_K_lag1.iloc[1],270.)
        self.assertTrue(np.isnan(z.t_K_lag1.iloc[2]))
        self.assertTrue(np.isnan(z.t_K_lag1.iloc[3]))
        self.assertEqual(z.t_K_lag1.iloc[4],273.)
if __name__=="__main__":unittest.main()
