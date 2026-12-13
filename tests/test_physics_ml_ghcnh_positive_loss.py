import unittest
import numpy as np
import pandas as pd
from scripts.physics_ml_ghcnh_positive_loss import integer_decimal,raw_diagnostics,decimal_sensitivity
from scripts.physics_ml_ghcnh_migration_audit import VARS
class PositiveLossTest(unittest.TestCase):
    def test_lexical_only(self):
        for x in ("45","045.0","45.0","45.00"):
            if x=="045.0":self.assertIsNone(integer_decimal(x))
            else:self.assertEqual(integer_decimal(x),45)
        for x in ("FG","45.1","99","100",""):
            self.assertIsNone(integer_decimal(x))
    def test_trace_keeps_missing_positive(self):
        r=dict(STATION="12345099999",LATITUDE=30.,LONGITUDE=20.,ELEVATION=1700.)
        t=pd.to_datetime(["2024-01-01T00:00Z","2024-01-01T01:00Z"],utc=True)
        d=pd.DataFrame(dict(time=t[:1],LATITUDE=30.,LONGITUDE=20.,ELEVATION=1700.))
        for k in VARS:
            d[k]=""
            for suf in ("_Source_Station_ID","_Source_Code","_Report_Type","_Quality_Code","_Measurement_Code"):
                d[k+suf]=""
        for k in ("visibility","pres_wx_MW1"):
            d[k+"_Source_Station_ID"]="WMO-12345"
            d[k+"_Source_Code"]="220"
            d[k+"_Report_Type"]="FM12"
            d[k+"_Quality_Code"]="1"
        d["visibility"]=".4";d["pres_wx_MW1"]="45.0"
        old=pd.DataFrame(dict(STATION=r["STATION"],time=t,slot=t,report_type="FM12",fog=1.,
              visibility_m_old=400.,manual_weather_codes="45",automated_weather_codes=""))
        a,w=raw_diagnostics(d,r,{"WMO-12345":"WMO"},old)
        self.assertEqual(a.first_block.tolist(),["weather_lexical","no_exact_time"])
        self.assertEqual(len(w),1)
        q=old.rename(columns={"visibility_m_old":"visibility_m"})
        j=decimal_sensitivity(q,d,r,{"WMO-12345":"WMO"})
        self.assertEqual(int(j.tp.sum()),1)
        self.assertEqual(int(j.new_missing_old_pos.sum()),1)
if __name__=="__main__":unittest.main()
