import unittest
import numpy as np
import pandas as pd
from kiri.fog_orography_thermo import corrected_weather,common_complete,MODES
class OrographyThermoTest(unittest.TestCase):
    def test_identity_and_lapse(self):
        z=corrected_weather([280.,280.,280.],[275.,275.,275.],[0.,100.,-100.])
        for name in MODES:
            self.assertAlmostEqual(z[name]["t_K"][0],280.)
            self.assertAlmostEqual(z[name]["td_K"][0],275.)
        self.assertAlmostEqual(z["lapse_dewpoint"]["t_K"][1],279.35)
        self.assertAlmostEqual(z["lapse_dewpoint"]["td_K"][1],274.82)
        self.assertAlmostEqual(z["lapse_dewpoint"]["t_K"][2],280.65)
    def test_bounds_and_saturation(self):
        z=corrected_weather([280.,280.],[279.9,275.],[500.,501.])
        for name in MODES:
            self.assertTrue(np.isnan(z[name]["t_K"][1]))
        self.assertAlmostEqual(z["lapse_dewpoint"]["depression_K"][0],0.)
    def test_complete_site(self):
        q=pd.DataFrame(dict(STATION=["a","a","b","b"],slot=[0,1,0,1],wind_ms=[1,1,1,1]))
        for mode in MODES:
            for k in ("t_K","td_K","depression_K"):q[mode+"_"+k]=1.
        q.loc[2,"lapse_dewpoint_td_K"]=np.nan
        self.assertEqual(common_complete(q,2),{"a"})
if __name__=="__main__":unittest.main()
