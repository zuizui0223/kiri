import unittest
import numpy as np
import pandas as pd
from scripts.physics_ml_dense_reference_transfer import hours,ref_summary

class DenseReferenceTransferTest(unittest.TestCase):
    def test_leap_year_and_disjoint_days(self):
        for year,n in [(2016,8784),(2018,8760),(2019,8760)]:
            h=hours(year)
            self.assertEqual(len(h),n)
            days=pd.DatetimeIndex([pd.Timestamp(year=year,month=m,day=d,tz="UTC")
                for m in range(1,13) for d in (1,8,15,22)])
            v=np.zeros(len(h))
            v[h.normalize().isin(days)]=1.
            r=ref_summary(h,v,20.,40.,days)
            self.assertEqual(r["ref_fog"],0)
            self.assertEqual(r["ref_known"],r["ref_n"])
            self.assertTrue(r["ref_ok"])
            self.assertEqual(r["ref_months"],12)
            v[:]=np.nan
            r=ref_summary(h,v,20.,40.,days)
            self.assertFalse(r["ref_ok"])
            self.assertEqual(r["ref_known"],0)
if __name__=="__main__":unittest.main()
