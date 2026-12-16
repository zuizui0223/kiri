import unittest
import numpy as np
from scripts.fog_sequence import metrics


class SequenceTests(unittest.TestCase):
    def sample(self, y, t=None):
        return metrics(np.array(y,float),np.arange(len(y))*60 if t is None else np.array(t),
                       np.ones(len(y),int))

    def test_censored(self):
        m = self.sample([1,1,None,1,0,1,0,1])
        self.assertEqual((m['runs'],m['bounded'],m['bounded_single'],m['starts']),(4,1,1,2))
        self.assertEqual(m['repeats'],1)

    def test_full(self):
        m = self.sample([0]+[1]*6+[0])
        self.assertEqual((m['all3'],m['all6'],m['bounded_median_slots']),(4,1,6))
        self.assertAlmostEqual(m['persistence'],5/6)

    def test_gap(self):
        m = self.sample([0,1,1,1,0,0],[0,60,151,210,270,330])
        self.assertEqual((m['runs'],m['bounded'],m['all3']),(2,0,0))

    def test_no_reports(self):
        m = self.sample([None]*7)
        self.assertTrue(np.isnan(m['persistence']) and np.isnan(m['share']))

    def test_calendar(self):
        m = self.sample([1,1]+[None]*22+[0,0])
        self.assertEqual(m['expected_pairs'],.5)
