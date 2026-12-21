import unittest
import numpy as np
import pandas as pd
from calibrate import offset,apply_offset,allowed

class Check(unittest.TestCase):
    def test_csv_geography_retains_numeric_medians_with_missing_fields(self):
        from calibrate import numeric_geography
        raw=pd.DataFrame({'lat':['36.15','',None,36.25],
                          'lon':['138.4','invalid',None,138.6],
                          'elev':['1005','','null',1007]})
        combined=pd.concat([raw,pd.DataFrame({'lat':[36.2],'lon':[138.5],'elev':[1006.]})],ignore_index=True)
        out=numeric_geography(combined)
        self.assertEqual(len(out),5)
        self.assertEqual(out.isna().sum().tolist(),[2,2,2])
        np.testing.assert_allclose(out.median().to_numpy(),[36.2,138.5,1006.])
    def test_monotone(self):
        p=np.array([.02,.04,.9])
        q=apply_offset(p,2.)
        self.assertTrue(np.all(np.diff(q)>0))
        self.assertTrue(np.all(q>p))
    def test_cal_matches_weighted_mean(self):
        p=np.array([.02,.04,.6,.11]); y=np.array([0.,0.,0.,1.]);w=np.array([.2,.2,.1,.5])
        q=apply_offset(p,offset(p,y,w))
        self.assertAlmostEqual(float(w@q),float(w@y),places=10)
    def test_disjoint_masks(self):
        self.assertFalse(allowed('east',2024,'east',2019))
        self.assertFalse(allowed('east',2024,'fuji',2024))
        self.assertTrue(allowed('east',2024,'fuji',2019))

if __name__=='__main__':unittest.main()
