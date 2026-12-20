import unittest
import numpy as np
from kiri.hybrid_calendar import schedules,measure,FAMILIES,DAY_PHASES,CLOCK_PHASES
class HybridCalendarTest(unittest.TestCase):
    def test_equal_budget_and_common_reference(self):
        d=schedules()
        self.assertEqual(len(d),len(FAMILIES)*len(DAY_PHASES)*len(CLOCK_PHASES))
        for dp in DAY_PHASES:
            ref=d[(dp,0,"spread6")][1]
            for cp in CLOCK_PHASES:
                for fam in FAMILIES:
                    m,r=d[(dp,cp,fam)]
                    self.assertEqual(m.sum(),1440)
                    self.assertEqual(r.sum(),3000)
                    np.testing.assert_array_equal(r,ref)
                    self.assertFalse(np.any(m&r))
    def test_transition_support(self):
        d=schedules()
        m=d[(0,0,"pairs3")][0];z=d[(0,0,"spread6")][0]
        self.assertGreater((m[:-1]&m[1:]).sum(),(z[:-1]&z[1:]).sum())
    def test_counts(self):
        r=measure(np.array([0.,1.,1.,np.nan]),np.array([0.,60.,120.,np.nan]),np.array([True]*4))
        self.assertEqual(r["known"],3);self.assertEqual(r["edges"],2)
        self.assertEqual(r["persistence"],1.)
if __name__=="__main__":unittest.main()
