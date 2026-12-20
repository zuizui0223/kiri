import unittest
import numpy as np
import pandas as pd
from scripts.full_calendar_weather import compare_support
class FullCalendarTest(unittest.TestCase):
    def test_label_mask_does_not_change_denominator(self):
        q=pd.DataFrame(dict(STATION=["a"]*3+["b"]*3,slot=[1,2,3]*2,
             fog=[0.,np.nan,1.,np.nan,0.,np.nan],p=[.1,.2,.3,.4,.5,np.nan],
             distance=[.1,.1,.7,.1,.1,np.nan]))
        r,t,f=compare_support(q,.5)
        self.assertEqual(r["full"]["slots"],6)
        self.assertEqual(r["label_conditioned"]["slots"],6)
        self.assertEqual(r["difference"]["recovered_supported_slots"],2)
        self.assertAlmostEqual(r["full"]["pooled_score_coverage"],4/6)
        self.assertAlmostEqual(r["label_conditioned"]["pooled_score_coverage"],2/6)
        self.assertTrue((t.score_lower_full>=t.score_lower_masked).all())
        self.assertTrue((t.score_upper_full<=t.score_upper_masked).all())
if __name__=="__main__":unittest.main()
