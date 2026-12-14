import unittest
import numpy as np
import pandas as pd
from scripts.physics_ml_height_offset_intervention import intervention,height_diagnostics,H

class HeightOffsetInterventionTest(unittest.TestCase):
    def test_static_and_rotated(self):
        d=pd.DataFrame({"STATION":["a"]*4+["b"]*4,
            "slot":pd.to_datetime(["2018-01-01","2018-01-02","2018-02-01","2018-02-02"]*2,utc=True),
            H:[1.,3.,5.,7.,101.,103.,105.,107.],"ELEVATION":[100.]*4+[200.]*4})
        z=intervention(d)
        np.testing.assert_allclose(z.h_static,[4.]*4+[104.]*4)
        np.testing.assert_allclose(z.h_month,[2.,2.,6.,6.,102.,102.,106.,106.])
        np.testing.assert_allclose(z.h_rotated,[3.,1.,7.,5.,103.,101.,107.,105.])
        r,_=height_diagnostics(z)
        self.assertAlmostEqual(r["between_station_variance"],2500.)
        self.assertAlmostEqual(r["within_station_variance"],5.)
        self.assertAlmostEqual(r["within_station_month_variance"],1.)
        with self.assertRaises(ValueError):intervention(d.assign(fog=0))

if __name__=="__main__":unittest.main()
