import unittest
import numpy as np
from kiri.external_temporal_calendar import calendar,label_windows,positive_run_count
from scripts.fresh_global_calendar import schedule
class ExternalTemporalCalendarTest(unittest.TestCase):
    def test_calendar(self):
        c=calendar()
        self.assertEqual(len(c),1152);self.assertEqual(c.window.nunique(),24)
        self.assertTrue(c.groupby("window").size().eq(48).all())
        self.assertFalse(set(c.slot)&set(schedule()))
    def test_unknown_and_invalid_spacing(self):
        np.testing.assert_allclose(label_windows([1,1,np.nan,0,1],[0,60,np.nan,180,300],range(5),2),[1,np.nan,np.nan,np.nan,np.nan],equal_nan=True)
    def test_known_and_boundary(self):
        np.testing.assert_allclose(label_windows([1,1,0,1],[0,60,120,180],[0,1,0,1],2),[1,np.nan,0,np.nan],equal_nan=True)
        self.assertEqual(positive_run_count([1,1,np.nan,1],[0,1,2,3],[0,60,np.nan,180]),2)
if __name__=="__main__":unittest.main()
