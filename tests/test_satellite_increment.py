import unittest
import numpy as np
import pandas as pd
from scripts.satellite_station_panel import schedule
from scripts.satellite_increment import solar_elevation,concordance
class SatelliteIncrementTests(unittest.TestCase):
    def test_schedule(self):
        for year in (2022,2024):
            d=schedule(year)
            self.assertEqual(len(d),96);self.assertFalse(d.slot.duplicated().any())
            self.assertEqual(d.groupby(d.slot.dt.date).split.nunique().max(),1)
        self.assertEqual(set(schedule(2022).split),{"test"})
        self.assertEqual(set(schedule(2024).split),{"train","cal"})
    def test_illumination(self):
        s=pd.Timestamp("2024-03-20T12:00:00Z")
        a=solar_elevation(s,np.array([0.,180.]),np.array([0.,0.]))
        self.assertGreater(a[0],80);self.assertLess(a[1],-80)
    def test_mixed_cell_concordance(self):
        d=pd.DataFrame(dict(slot=[0,0,0,1],era5_native_lat=[1]*4,era5_native_lon=[2]*4,fog=[0,1,0,0],baseline=[.2,.2,.2,.5],fused=[.1,.9,.1,.5]))
        r=concordance(d,["baseline","fused"])
        self.assertEqual(r["mixed_column_times"],1)
        self.assertAlmostEqual(r["mean_auc"]["baseline"],.5)
        self.assertAlmostEqual(r["mean_auc"]["fused"],1.)
if __name__=="__main__":unittest.main()
