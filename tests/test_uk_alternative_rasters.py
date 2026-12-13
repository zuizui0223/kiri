import unittest
import numpy as np
from scripts.uk_alternative_rasters import convert_bio,cell,tile,pixel_bounds

class AlternativeRaster(unittest.TestCase):
    def test_units(self):
        self.assertAlmostEqual(convert_bio(1,[2832],.1,-273.15)[0],10.05)
        self.assertAlmostEqual(convert_bio(17,[500],.1,0.)[0],150.)
        with self.assertRaises(ValueError):convert_bio(1,[10],1.,0.)
    def test_cells(self):
        self.assertEqual(tile(*cell(-.1,51.2)),"Copernicus_DSM_COG_30_N51_00_W001_00_DEM")
        self.assertEqual(pixel_bounds((1/1200,0,0,0,-1/1200,52),0,612),(1100,1200,0,100))
