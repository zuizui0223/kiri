import unittest
import numpy as np
import pandas as pd
from scripts.physics_ml_geometry_gain_decomposition import decomposition

class GeometryGainTest(unittest.TestCase):
    def test_exact_partition(self):
        d=pd.DataFrame(dict(STATION=["a","a","b","b"],fog=[0,1,0,0],
            a=[.3,.7,.4,.4],b=[.2,.8,.2,.2]))
        r,z=decomposition(d,"a","b")
        self.assertAlmostEqual(r["total"]["gain"],.085)
        self.assertAlmostEqual(r["site_mean"]["gain"],.06)
        self.assertAlmostEqual(r["centered"]["gain"],.025)
        np.testing.assert_allclose(z.total_gain,z.mean_gain+z.centered_gain)
        self.assertAlmostEqual(r["fog_contribution"]+r["nonfog_contribution"],r["total"]["gain"])

if __name__=="__main__":unittest.main()
