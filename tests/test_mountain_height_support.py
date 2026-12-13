import unittest
import numpy as np
from kiri.mountain_height_support import bracket
class MountainHeightTest(unittest.TestCase):
    def test_reasons(self):
        h=[10.,100.,400.];v=np.tile([0.,1.,2.],(3,1))
        self.assertEqual(bracket(h,v,-1.,0.)[0],"below_model_ground")
        self.assertEqual(bracket(h,v,5.,0.)[0],"below_lowest_center")
        self.assertEqual(bracket(h,v,401.)[0],"above_highest_center")
        self.assertEqual(bracket(h,v,200.)[0],"excessive_gap")
        self.assertEqual(bracket(h,v,200.,max_gap=500.)[0],"direct_bracket")
        np.testing.assert_allclose(bracket(h,v,55.)[2],.5)
        self.assertEqual(bracket(h,v,400.)[1],0.)
        v[0,1]=np.nan
        self.assertEqual(bracket(h,v,55.)[0],"missing_field")
        self.assertEqual(bracket(h[::-1],v,55.)[0],"invalid_profile")
if __name__=="__main__":unittest.main()
