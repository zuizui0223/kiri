import unittest
import numpy as np
from kiri.fog_pair_model_contrast import evaluate,HOURS
class PairContrastTest(unittest.TestCase):
    def test_disjoint_reference_and_support(self):
        h=np.arange(HOURS);t=h*60.
        planned=(h//24)%3==0;target=planned&(h%24!=0)
        a=dict(fog=np.ones(HOURS),time=t,visibility=np.full(HOURS,200.))
        b=dict(fog=np.zeros(HOURS),time=t,visibility=np.full(HOURS,5000.))
        pa={"m":np.where(target,.8,np.nan)};pb={"m":np.where(target,.1,np.nan)}
        z=evaluate(a,b,pa,pb,planned,target)
        self.assertAlmostEqual(z["reference"]["delta"],1.)
        self.assertAlmostEqual(z["reference_lower"]["delta"],1.)
        self.assertAlmostEqual(z["m"]["delta"],.7)
        self.assertAlmostEqual(z["m_matched"]["delta"],.7)
        self.assertEqual(z["reference"]["hours"],int((~planned).sum()))
        a["fog"][target]=np.nan
        z=evaluate(a,b,pa,pb,planned,target)
        self.assertFalse(z["sample"]["gate"])
        self.assertFalse(z["m_matched"]["gate"])
        self.assertTrue(z["reference"]["gate"])
if __name__=="__main__":unittest.main()
