import unittest
import pandas as pd
from scripts.antecedent_satellite_cooling import compare
class AntecedentSatelliteTest(unittest.TestCase):
    def test_orientation_and_equal_pair_weight(self):
        d=pd.DataFrame(dict(pair_id=["a","a","b"],block=["x","x","y"],day=["1","2","3"],
            bt=[-1.,-2.,2.],air=[-2.,-1.,1.]))
        a=compare(d,"bt","air")
        self.assertEqual(a["satellite_lower_concordance_equal_pair"],.5)
        self.assertAlmostEqual(a["satellite_lower_concordance_event"],2/3)
        self.assertEqual(a["sign_agreement_equal_pair"],1.)
        self.assertEqual(compare(d.iloc[:0],"bt","air"),{"events":0})
if __name__=="__main__":unittest.main()
