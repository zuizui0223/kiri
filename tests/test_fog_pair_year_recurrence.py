import unittest
import numpy as np
from scripts.fog_pair_year_recurrence import evaluate_pair,HOURS
class FogPairYearRecurrenceTest(unittest.TestCase):
    def test_fixed_direction(self):
        t=np.arange(HOURS)*60.
        z=evaluate_pair(np.ones(HOURS),t,np.zeros(HOURS),t)
        self.assertTrue(all(a["gate"] for a in z.values()))
        for a in z.values():self.assertAlmostEqual(a["delta"],1.)
    def test_unavailable(self):
        t=np.arange(HOURS)*60.
        z=evaluate_pair(np.full(HOURS,np.nan),t,np.zeros(HOURS),t)
        self.assertFalse(any(a["gate"] for a in z.values()))
if __name__=="__main__":unittest.main()
