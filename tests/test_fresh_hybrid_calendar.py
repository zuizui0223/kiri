import unittest
import numpy as np
import pandas as pd
from scripts.fresh_hybrid_calendar import replay,HOURS,TEMPLATE
class FreshHybridCalendarTest(unittest.TestCase):
    def test_same_nonleap_template(self):
        for k in ("month","day","hour"):
            np.testing.assert_array_equal(getattr(HOURS,k),getattr(TEMPLATE,k))
    def test_sparse_replay(self):
        d=pd.DataFrame(dict(STATION=["a","a","b"],slot=HOURS[:3],time=HOURS[:3],fog=[1.,np.nan,0.],LATITUDE=[1.]*3,LONGITUDE=[2.]*3,ELEVATION=[3.]*3))
        old=d.iloc[:1].copy()
        self.assertEqual(replay(d[d.STATION.eq("a")],old,HOURS[:1],{"a"}),1)
        old["fog"]=0.
        with self.assertRaises(ValueError):replay(d[d.STATION.eq("a")],old,HOURS[:1],{"a"})
if __name__=="__main__":unittest.main()
