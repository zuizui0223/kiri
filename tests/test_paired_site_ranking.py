import unittest
import pandas as pd
from kiri.paired_site_ranking import paired_site_auc
class TestRanking(unittest.TestCase):
    def test_pairs(self):
        d=pd.DataFrame(dict(STATION=["a","a","b","b","b","c"],fog=[0,1,0,1,1,0],
            a=[.2,.1,.1,.4,.5,.5],b=[.1,.2,.8,.2,.3,.9]))
        z=paired_site_auc(d,"a","b")
        self.assertEqual(z["mixed_sites"],2)
        self.assertEqual(z["pairs"],3)
        self.assertAlmostEqual(z["pair_weighted_gain"],-1/3)
        self.assertAlmostEqual(z["equal_site_gain"],0.)
        self.assertIsNone(z["site_bootstrap95"])
    def test_no_mixed(self):
        d=pd.DataFrame(dict(STATION=["a","b"],fog=[0,1],a=[.1,.2],b=[.2,.3]))
        self.assertIsNone(paired_site_auc(d,"a","b")["pair_weighted_gain"])
if __name__=="__main__":unittest.main()
