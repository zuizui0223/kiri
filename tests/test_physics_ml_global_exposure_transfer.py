import unittest
import pandas as pd
from scripts.physics_ml_global_exposure_transfer import query_frame,sites
from scripts.fresh_global_calendar import schedule

class GlobalExposureTransferTest(unittest.TestCase):
    def test_metadata_night_frame(self):
        p=dict(year=2019,schedule=schedule().astype(str).tolist(),sites=[
            {"id":"0001","LON":10.,"LAT":40.,"ELEV(M)":100.},
            {"id":"0002","LON":-10.,"LAT":-40.,"ELEV(M)":200.}])
        q=query_frame(p)
        self.assertEqual(q.STATION.nunique(),2)
        self.assertTrue(q.nominal_illumination.eq("night").all())
        self.assertNotIn("fog",q)
        self.assertFalse(q.duplicated(["STATION","slot"]).any())
        p["sites"].append({"id":"0003","LON":10.1,"LAT":40.1,"ELEV(M)":100.})
        with self.assertRaises(ValueError):query_frame(p)

if __name__=="__main__":unittest.main()
