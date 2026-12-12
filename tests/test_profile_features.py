import unittest
import numpy as np
from kiri.profile_features import feature_row,relative_humidity_water
class Test(unittest.TestCase):
    def test_queries(self):
        h=[500,300,100,10];t=[270,275,280,282];rh=[.8,.9,.95,.98];l=[0,.02,.04,.01];i=[0,.01,0,0];c=[0,.3,.5,.2]
        r=feature_row(h,t,rh,l,i,c,100)
        self.assertAlmostEqual(r["era5_lowest_height_offset_m"],-90)
        self.assertAlmostEqual(r["era5_max_lwc_near"],.04)
        self.assertAlmostEqual(r["era5_nearest_liquid_level_offset_m"],0)
        self.assertAlmostEqual(r["era5_lwc_at_2m"],.0398)
        r=feature_row(h,t,rh,l,i,c,700)
        self.assertTrue(np.isnan(r["era5_lwc_at_2m"]))
        self.assertTrue(np.isnan(r["era5_max_lwc_near"]))
    def test_rh(self):
        self.assertAlmostEqual(float(relative_humidity_water(100000,273.15,0)),0)
        self.assertTrue(np.isnan(relative_humidity_water(100000,100,.005)))
if __name__=="__main__":unittest.main()
