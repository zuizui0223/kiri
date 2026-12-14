import unittest
import numpy as np
import pandas as pd
from scripts.physics_ml_local_weather_substitution import decode,substitute

class LocalWeatherSubstitutionTest(unittest.TestCase):
    def test_report_selection_and_qc(self):
        d=pd.DataFrame([
            dict(STATION="01234567890",DATE="2017-01-03T00:02:00Z",REPORT_TYPE="FM-15",
                 VIS="000500,1,N,1",TMP="+0010,1",DEW="+0008,1",WND="090,1,N,0010,1",LATITUDE="40",LONGITUDE="20",ELEVATION="100",MW1="45,1"),
            dict(STATION="01234567890",DATE="2017-01-03T00:10:00Z",REPORT_TYPE="FM-15",
                 VIS="010000,1,N,1",TMP="+0030,1",DEW="+0000,1",WND="090,1,N,0030,1",LATITUDE="40",LONGITUDE="20",ELEVATION="100",MW1="00,1")])
        slots=pd.DatetimeIndex(["2017-01-03T00:00:00Z"])
        a=decode(d,"01234567890",slots)
        self.assertEqual(len(a),1)
        self.assertEqual(a.fog.iloc[0],1)
        self.assertAlmostEqual(a.obs_t_K.iloc[0],274.15)
        self.assertAlmostEqual(a.obs_depression_K.iloc[0],.2)
        self.assertAlmostEqual(a.obs_wind_ms.iloc[0],1)
        dup=d.iloc[[0]].copy()
        dup["TMP"]="+0040,1"
        a=decode(pd.concat([d,dup]),"01234567890",slots)
        self.assertTrue(a.obs_t_K.isna().all())
    def test_only_requested_fields_change(self):
        d=pd.DataFrame(dict(surface_t_K=[270.],surface_depression_K=[3.],wind10_ms=[4.],
          obs_t_K=[275.],obs_depression_K=[1.],obs_wind_ms=[2.],height_offset_m=[120.]))
        a=substitute(d,"local_thermo")
        self.assertEqual(a.surface_t_K.iloc[0],275.)
        self.assertEqual(a.surface_depression_K.iloc[0],1.)
        self.assertEqual(a.wind10_ms.iloc[0],4.)
        a=substitute(d,"local_wind")
        self.assertEqual(a.surface_t_K.iloc[0],270.)
        self.assertEqual(a.wind10_ms.iloc[0],2.)
        self.assertEqual(a.height_offset_m.iloc[0],120.)
        self.assertEqual(d.surface_t_K.iloc[0],270.)

if __name__=="__main__":unittest.main()
