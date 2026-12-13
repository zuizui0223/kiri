import unittest
import numpy as np
try:
    from kiri.geos_grid import ground_scan,nearest_axis
    AVAILABLE=True
except ImportError:
    AVAILABLE=False
@unittest.skipUnless(AVAILABLE,"pyproj required for satellite grid tests")
class Test(unittest.TestCase):
    def test_axis(self):
        i,ok,s=nearest_axis([.2,.1,0,-.1,-.2],[.11,-.19,.3,np.nan])
        np.testing.assert_array_equal(i[:2],[1,4]);np.testing.assert_array_equal(ok,[1,1,0,0])
    def test_subsatellite(self):
        a=dict(perspective_point_height=35786023,semi_major_axis=6378137,semi_minor_axis=6356752.31414,longitude_of_projection_origin=-75,sweep_angle_axis="x")
        x,y,z,ok=ground_scan([-75,105],[0,0],a)
        self.assertAlmostEqual(x[0],0);self.assertAlmostEqual(y[0],0);self.assertAlmostEqual(z[0],0)
        np.testing.assert_array_equal(ok,[True,False])
if __name__=="__main__":unittest.main()
