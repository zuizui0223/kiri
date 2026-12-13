import unittest
import numpy as np
import pandas as pd
from kiri.transfer_decomposition import auc_parts,brier_parts,loss_concentration
class TransferDecompositionTest(unittest.TestCase):
    def test_exact_auc(self):
        d=pd.DataFrame(dict(STATION=["a","a","b","b"],fog=[1,0,1,0],p=[.8,.7,.4,.3]))
        r=auc_parts(d,"p","STATION")
        self.assertEqual(r["within_auc"],1.)
        self.assertEqual(r["between_auc"],.5)
        self.assertEqual(r["auc"],.75)
        self.assertEqual(r["within_pairs"],2)
    def test_constant_within(self):
        d=pd.DataFrame(dict(STATION=["a","a","b","b"],fog=[1,0,1,0],p=[.8,.8,.2,.2],ref=[.5]*4))
        self.assertEqual(auc_parts(d,"p","STATION")["within_auc"],.5)
        r,_=brier_parts(d,"p","STATION")
        self.assertAlmostEqual(r["brier"],.34)
        self.assertAlmostEqual(r["group_mean_bias_squared"],.09)
        self.assertAlmostEqual(r["centered_error"],.25)
        c=loss_concentration(d,"p","ref")
        self.assertAlmostEqual(c["excess_brier"],.09)
        self.assertAlmostEqual(c["fog_contribution"]+c["nonfog_contribution"],.09)
    def test_no_mixed_groups(self):
        d=pd.DataFrame(dict(STATION=["a","b"],fog=[1,0],p=[.8,.2]))
        r=auc_parts(d,"p","STATION")
        self.assertIsNone(r["within_auc"]);self.assertEqual(r["between_auc"],1.)
if __name__=="__main__":unittest.main()
