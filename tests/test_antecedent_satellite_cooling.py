import unittest
import pandas as pd
from scripts.antecedent_satellite_cooling import compare,c13_stamps
class AntecedentSatelliteTest(unittest.TestCase):
    def test_archive_filename(self):
        key="ABI-L2-CMIPC/2021/001/00/OR_ABI-L2-CMIPC-M6C13_G16_s20210010001104_e20210010003477_c20210010003555.nc"
        self.assertEqual(c13_stamps(key).groups(),("20210010001104","20210010003477"))
        self.assertIsNone(c13_stamps(key.replace("C13","C14")))
        self.assertIsNone(c13_stamps(key.replace("G16","G17")))
        self.assertIsNone(c13_stamps(key.replace("CMIPC","CMIPF")))
    def test_orientation_and_equal_pair_weight(self):
        d=pd.DataFrame(dict(pair_id=["a","a","b"],block=["x","x","y"],day=["1","2","3"],
            bt=[-1.,-2.,2.],air=[-2.,-1.,1.]))
        a=compare(d,"bt","air")
        self.assertEqual(a["satellite_lower_concordance_equal_pair"],.5)
        self.assertAlmostEqual(a["satellite_lower_concordance_event"],2/3)
        self.assertEqual(a["sign_agreement_equal_pair"],1.)
        self.assertEqual(compare(d.iloc[:0],"bt","air"),{"events":0})
if __name__=="__main__":unittest.main()
