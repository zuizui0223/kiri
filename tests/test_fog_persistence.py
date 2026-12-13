import unittest
import numpy as np
from kiri.fog_persistence import lag_stats,positive_runs,sampling_capture
class FogPersistenceTest(unittest.TestCase):
    def test_exact_null_without_replacement(self):
        y=[1,1,0,0];t=np.arange(4)*60
        s=lag_stats(y,t,[0,0,0,0],1)
        self.assertEqual(s["pairs"],3);self.assertEqual(s["both_fog"],1)
        self.assertAlmostEqual(s["expected_both_fog"],.5)
        self.assertEqual(s["previous_fog"],2)
        s=lag_stats(y,t,[0,1,0,1],1)
        self.assertAlmostEqual(s["expected_both_fog"],.75)
    def test_station_without_any_known_labels(self):
        s=lag_stats(np.full(4,np.nan),np.full(4,np.nan),[0,1,0,1],1)
        self.assertEqual(s["pairs"],0)
        self.assertEqual(s["expected_both_fog"],0.)
        self.assertEqual(positive_runs(np.full(4,np.nan),np.full(4,np.nan)),[])
    def test_known_all_nonfog(self):
        s=lag_stats([0,0,0,0],np.arange(4)*60,[0,1,0,1],1)
        self.assertEqual(s["pairs"],3)
        self.assertEqual(s["expected_both_fog"],0.)
    def test_gap_and_censoring(self):
        y=[0,1,1,np.nan,1,0,1,1,0]
        t=np.arange(len(y))*60
        r=positive_runs(y,t)
        self.assertEqual([a["positive_reports"] for a in r],[2,1,2])
        self.assertEqual([a["bounded_by_clear"] for a in r],[False,False,True])
        self.assertEqual(r[2]["positive_span_hours"],1.)
        self.assertEqual(r[2]["observed_clear_bracket_hours"],3.)
        self.assertEqual(lag_stats(y,t,[0]*len(y),1)["pairs"],6)
    def test_bad_actual_spacing(self):
        r=positive_runs([0,1,1,0],[0,45,150,180])
        self.assertEqual(len(r),2)
        self.assertFalse(any(v["bounded_by_clear"] for v in r))
    def test_fixed_sampling_phases(self):
        self.assertEqual(sampling_capture(2,4,6),(.5,0.))
        self.assertEqual(sampling_capture(2,10,6),(1.,.5))
if __name__=="__main__":unittest.main()
