import unittest
import numpy as np
import pandas as pd
from scripts.fog_model_diel_recurrence import both_years, NAMES
class DielRecurrenceTest(unittest.TestCase):
    def test_reference_sign_not_discovery(self):
        q=pd.DataFrame(dict(station_a=["a","a","c","c"],station_b=["b","b","d","d"],year=[2018,2019]*2,gate=[True,True,True,False],reference=[-.03,-.02,.03,.04]))
        for name in NAMES:q[name]=[-.02,-.02,.02,.01]
        r=both_years(q)["rich"]
        self.assertEqual(r["selected"],2)
        self.assertEqual(r["both_evaluable"],1)
        self.assertEqual(r["both_correct"],1)
if __name__=="__main__":unittest.main()
