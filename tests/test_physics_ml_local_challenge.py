import unittest
import numpy as np
import pandas as pd
from scripts.physics_ml_local_challenge import report_pairs,site_block

class LocalChallengeTest(unittest.TestCase):
    def test_equal_cell_time_weight(self):
        # First cell-time contains three pairs, second only one.
        t=pd.to_datetime(["2021-01-01"]*3+["2021-01-02"],utc=True)
        p=pd.DataFrame(dict(slot=t,day=t.strftime("%Y-%m-%d"),
            cell_lat=[30.,30.,30.,31.],cell_lon=[250.,250.,250.,251.],
            pos_station=["a","a","a","b"],neg_station=["c","d","e","f"],
            a_concordance=[0.,0.,0.,1.],b_concordance=[1.,1.,1.,.5]))
        r=report_pairs(p,["a","b"],[("a","b")])
        self.assertEqual(r["mixed_column_times"],2)
        self.assertEqual(r["pairs"],4)
        self.assertAlmostEqual(r["mean_cell_concordance"]["a"],.5)
        self.assertAlmostEqual(r["mean_cell_concordance"]["b"],.75)
        self.assertAlmostEqual(r["contrasts"]["a__b"]["delta"],.25)
        self.assertFalse(r["passes_pair_gate"])
    def test_empty_and_blocks(self):
        p=pd.DataFrame(columns=["slot","day","cell_lat","cell_lon","pos_station","neg_station"])
        self.assertEqual(report_pairs(p,[],[])["pairs"],0)
        d=pd.DataFrame({"LONGITUDE":[-100.1,-100.2],"LATITUDE":[40.1,40.2]})
        self.assertEqual(site_block(d).nunique(),1)

if __name__=="__main__":unittest.main()
