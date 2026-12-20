import unittest
import numpy as np
from kiri.fog_diel_profile import evaluate,profile,HOURS,DAYS
class DielProfileTest(unittest.TestCase):
    def test_independent_shape(self):
        sun=np.tile(np.repeat([-20.,20.],12),365)
        y=(sun<0).astype(float)
        a,b=evaluate(y,sun,0,.5)
        for r in (a,b):
            self.assertTrue(r["gate"])
            self.assertAlmostEqual(r["mean_rate"],.5)
            self.assertAlmostEqual(r["contrast"],1.)
            self.assertAlmostEqual(r["contrast_lower"],1.)
    def test_missing_night_and_polar(self):
        sun=np.tile(np.repeat([-20.,20.],12),365);y=np.zeros(HOURS);y[sun<0]=np.nan
        r=profile(y,sun,np.ones(DAYS,bool),.5)
        self.assertFalse(r["gate"]);self.assertIsNone(r["contrast"])
        r=profile(np.zeros(HOURS),np.ones(HOURS)*30,np.ones(DAYS,bool),.5)
        self.assertFalse(r["gate"])
if __name__=="__main__":unittest.main()
