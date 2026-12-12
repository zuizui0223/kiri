import unittest
import numpy as np
from kiri.terrain_thermo import es_water,dewpoint,candidates
class Test(unittest.TestCase):
    def test_roundtrip(self):
        t=np.array([250.,273.15,290.])
        np.testing.assert_allclose(dewpoint(es_water(t)),t)
    def test_zero_and_scope(self):
        r=candidates([280,280,280],[.8,.8,.8],[0,-100,501])
        for v in r.values():
            self.assertAlmostEqual(v["t_K"][0],280);self.assertAlmostEqual(v["rh_water"][0],.8)
            self.assertTrue(np.isnan(v["t_K"][2]))
        self.assertAlmostEqual(r["lapse_mixing_ratio"]["t_K"][1],280.65)
        self.assertAlmostEqual(r["lapse_const_rh"]["rh_water"][1],.8)
if __name__=="__main__":unittest.main()
