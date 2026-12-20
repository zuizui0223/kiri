import unittest
import pandas as pd
from scripts.satellite_subgrid_audit import pair_rows,variants,summarize
class SubgridAuditTest(unittest.TestCase):
    def panel(self):
        d=pd.DataFrame(dict(slot=pd.to_datetime(["2022-01-01T12:00:00Z"]*3),time=["2022-01-01T12:01:00Z","2022-01-01T12:05:00Z","2022-01-01T12:06:00Z"],day=["2022-01-01"]*3,
           STATION=["001","002","003"],fog=[1,0,0],LATITUDE=[35.,35.01,35.04],LONGITUDE=[-80.,-80.,-80.],
           ELEVATION=[100.,105.,200.],block=["-40:17"]*3,era5_native_lat=[35.]*3,era5_native_lon=[280.]*3,
           sat_x=[1,1,3],sat_y=[2,2,2],scan_key=["a"]*3,p_era5=[.2,.2,.3],p_era5_thermal=[.8,.2,.3]))
        return d
    def test_actual_pairs(self):
        d=self.panel();m=["p_era5","p_era5_thermal"];p=pair_rows(d,m,actual=True)
        self.assertEqual(len(p),2)
        v=variants(p,True)
        self.assertEqual(len(v["within_10min_same_satellite_pixel"]),1)
        self.assertEqual(len(v["within_10min_different_satellite_pixel"]),1)
        self.assertEqual(len(v["within_10min_elevation_matched"]),1)
        r=summarize(p,m)
        self.assertEqual(r["mixed_column_times"],1)
        self.assertEqual(r["mean_cell_concordance"]["p_era5"],.25)
        self.assertEqual(r["paired_gain"]["p_era5_thermal"]["mean"],.75)
        self.assertIsNone(r["paired_gain"]["p_era5_thermal"]["day_cluster"])
    def test_nominal_and_duplicates(self):
        d=self.panel()
        self.assertEqual(len(pair_rows(d)),2)
        with self.assertRaises(ValueError):pair_rows(pd.concat([d,d]))
        self.assertEqual(len(pair_rows(d[d.fog.eq(0)])),0)
if __name__=="__main__":unittest.main()
