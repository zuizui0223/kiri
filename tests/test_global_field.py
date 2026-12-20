import unittest
import numpy as np
from kiri.field import query_liquid,ExposureAccumulator
from kiri.grid import tile_spec,locate
class Test(unittest.TestCase):
    def test_union_and_unresolved(self):
        b=np.array([[[0.,10.]],[[0.,20.]],[[0.,0.]]])
        t=np.array([[[20.,30.]],[[10.,30.]],[[0.,0.]]])
        a=np.array([[[True,True]],[[True,True]],[[False,False]]])
        k=np.array([[[True,True]],[[True,True]],[[False,True]]])
        r=query_liquid(b,t,a,k,[0,0,-1],[15,25,15],weights=[1,1,2],chunk=1)
        np.testing.assert_allclose(r["lower"][:2],[.25,.5])
        np.testing.assert_allclose(r["upper"][:2],[.75,1])
        np.testing.assert_allclose(r["probability_conditional"][:2],[.5,1])
        self.assertTrue(np.isnan(r["lower"][2]))
    def test_known_positive_even_unknown_other_layer(self):
        r=query_liquid([[[0,0]]],[[[10,0]]],np.array([[[True,False]]]),np.array([[[True,False]]]),0,5)
        self.assertEqual(r["lower"],1);self.assertEqual(r["resolved_mass"],1)
    def test_stream(self):
        x=ExposureAccumulator((2,))
        x.update([.8,.3],["fused","weather_only"],0,1)
        x.update([np.nan,.5],["unresolved","fused"],1,2)
        r=x.finish()
        np.testing.assert_allclose(r["frequency_conditional"],[.8,.4])
        np.testing.assert_allclose(r["lower_frequency"],[.4,.4])
        np.testing.assert_allclose(r["upper_frequency"],[.9,.4])
        with self.assertRaises(ValueError):x.update([0,0],["fused","fused"],3,4)
    def test_grid(self):
        self.assertEqual(tile_spec(138,37)["width"],1200)
        self.assertEqual(locate(180,0),("N00W180",1199,0))
        self.assertEqual(locate(138,37),("N37E138",1199,0))
if __name__=="__main__":unittest.main()
