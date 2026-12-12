import unittest
import numpy as np
from kiri.global_index import *
class Test(unittest.TestCase):
    def test_inventory(self):
        self.assertEqual(tile_keys("Copernicus_DSM_COG_30_S04_00_E037_00_DEM\nCopernicus_DSM_COG_30_N23_00_E120_00_DEM/",DEM_PATTERN),[(37,-4),(120,23)])
        self.assertEqual(wc_origin(-1,-1),(-3,-3))
    def test_dateline(self):
        self.assertEqual(native_ids(180,0),native_ids(-180,0))
        self.assertEqual(len(tile_native_ids(179,0)),25)
        self.assertEqual(len(np.intersect1d(tile_native_ids(179,0),tile_native_ids(-180,0))),5)
        np.testing.assert_array_equal(native_ids([-179.99,180.01],[0,0]),[native_ids(180,0)]*2)
    def test_poles_and_roundtrip(self):
        a=np.array([0,1439,1440,721*1440-1])
        lon,lat=native_coords(a)
        np.testing.assert_array_equal(native_ids(lon,lat),a)
        self.assertEqual(len(tile_native_ids(179,89)),25)
if __name__=="__main__":unittest.main()
