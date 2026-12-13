import unittest
import pandas as pd
from scripts.uk_historical_fog_pairs import period_contrast,audit
class HistoricalPairs(unittest.TestCase):
    def test_missing_year_not_zero(self):
        p=pd.DataFrame(dict(a=["a"],b=["b"],early_difference=[.02],late_difference=[.02],same_direction=[True],early_strong=[True]))
        r=pd.DataFrame({y:[.03,.01] for y in range(2015,2025)},index=["a","b"])
        c=pd.DataFrame(1.,index=r.index,columns=r.columns)
        r.loc["b",2015]=float("nan")
        n,m,d=period_contrast(p,r,c,range(2015,2021),0)
        self.assertEqual(n[0],5);self.assertAlmostEqual(m[0],.02);self.assertEqual(d[0],1)
        t=audit(p,r,c)
        self.assertEqual(t[0]["historical_supported"],1)
        self.assertEqual(t[1]["historical_supported"],0)
    def test_unknown_labels(self):
        p=pd.DataFrame(dict(a=["a"],b=["b"]))
        r=pd.DataFrame({2015:[.03,.01]},index=["a","b"])
        c=pd.DataFrame(.8,index=r.index,columns=r.columns)
        self.assertEqual(period_contrast(p,r,c,[2015],1)[2][0],0)
if __name__=="__main__":unittest.main()
