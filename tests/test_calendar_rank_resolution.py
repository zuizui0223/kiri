import unittest
import numpy as np
import pandas as pd
from kiri.calendar_rank_resolution import pair_data,interval_order,rank_bounds,decision_summary,paired_site_bootstrap
class CalendarRankResolutionTest(unittest.TestCase):
    def test_partial_order_and_ranks(self):
        a=np.array([.01,.02,.5]);b=np.array([.03,.04,.6])
        i,j=np.triu_indices(3,1)
        np.testing.assert_array_equal(interval_order(a,b,i,j),[0,-1,-1])
        lo,hi=rank_bounds(a,b)
        np.testing.assert_array_equal(lo,[1,1,3]);np.testing.assert_array_equal(hi,[2,2,3])
    def test_ties_not_errors(self):
        x=decision_summary([1,1,0,-1],[1,0,1,1])
        self.assertEqual(x["correct"],1);self.assertEqual(x["reversed"],1)
        self.assertEqual(x["decision_reference_ties"],1)
        self.assertAlmostEqual(x["concordance"],.5)
    def test_pair_replay_and_bootstrap(self):
        q=pd.DataFrame(dict(STATION=list("abcdef"),block=list("abcdef"),zone=["x"]*6,elev_class=["low"]*6,
          k=np.arange(6),n=[10]*6,reference_k=np.arange(6),reference_n=[10]*6,y=np.arange(6)/10))
        d=pair_data(q)
        self.assertEqual(decision_summary(d["point"],d["ref"])["concordance"],1.)
        r=paired_site_bootstrap(q,d,d["point"],d["point"],draws=30)
        np.testing.assert_allclose(r["concordance_delta95"],[0,0])
if __name__=="__main__":unittest.main()
