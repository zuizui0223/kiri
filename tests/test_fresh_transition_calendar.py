import unittest
import pandas as pd
from kiri.fresh_transition_calendar import calendar,select
from scripts.fresh_global_calendar import blocks
class FreshTransitionCalendarTest(unittest.TestCase):
    def test_fixed_calendar(self):
        d=calendar()
        self.assertEqual(len(d),1152)
        self.assertEqual(d.window.nunique(),24)
        self.assertTrue(d.groupby("window").size().eq(48).all())
        self.assertTrue(d.slot.dt.year.eq(2017).all())
    def test_exclusion(self):
        d=pd.DataFrame({"id":["a","b","c","d","e"],"LON":[10,11,13,20,-90],"LAT":[10,10,10,10,40],"ELEV(M)":[10,500,1600,10,10]})
        q=select(d,{"c"},set(blocks([10],[10])))
        self.assertEqual(set(q.id),{"d"})
if __name__=="__main__":unittest.main()
