import unittest
import numpy as np
from kiri.fog_model_diel_validation import site_profiles,profile,MODELS,HOURS
from kiri.synchronous_fog_contrasts import MONTH
class ModelDielTest(unittest.TestCase):
    def test_disjoint_calendar(self):
        h=np.arange(HOURS)
        sun=np.where(h%24<12,-20.,20.)
        y=(sun<0).astype(float)
        day=h//24
        planned=(day%3==0)
        target=planned&(h%24!=0)
        lab=np.where(target,y,np.nan)
        pred={k:np.where(target,.8*y+.1,np.nan) for k in MODELS}
        r=site_profiles(y,lab,pred,sun,planned,target,.5)
        self.assertTrue(r["reference"]["gate"])
        self.assertAlmostEqual(r["reference"]["contrast"],1.)
        self.assertAlmostEqual(r["onset_only"]["contrast"],.8)
        self.assertAlmostEqual(r["observed_sparse"]["contrast"],1.)
        self.assertEqual(r["reference"]["day_planned"]+r["reference"]["night_planned"],int((~planned).sum()))
    def test_reject_leakage(self):
        sun=np.tile(np.repeat([-20.,20.],12),365)
        y=np.zeros(HOURS);m=np.zeros(HOURS,bool)
        with self.assertRaises(ValueError):site_profiles(y,y,{k:y for k in MODELS},sun,m,m,.5)
    def test_polar_no_support(self):
        r=profile(np.zeros(HOURS),np.full(HOURS,20.),np.ones(HOURS,bool),.5,10,10)
        self.assertFalse(r["gate"])
if __name__=="__main__":unittest.main()
