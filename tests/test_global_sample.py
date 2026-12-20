import unittest
import numpy as np
import pandas as pd
from kiri.global_index import tile_native_ids
from kiri.global_sample import SCHEDULE,MONTHLY,select_columns
class Test(unittest.TestCase):
    def test_schedule(self):
        self.assertEqual(len(SCHEDULE),192);self.assertEqual(len(MONTHLY),48)
        self.assertFalse(SCHEDULE.has_duplicates)
    def test_native_sample(self):
        t=pd.DataFrame({"west":[179,-180],"south":[0,0]})
        f=np.unique(np.r_[tile_native_ids(179,0),tile_native_ids(-180,0)])
        a,b=select_columns(f,t)
        self.assertEqual(len(a),6);np.testing.assert_array_equal(b,f)
if __name__=="__main__":unittest.main()
