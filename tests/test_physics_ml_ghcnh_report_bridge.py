import unittest
import numpy as np
import pandas as pd
from scripts.physics_ml_ghcnh_report_bridge import candidate,collapse,compare,summarize,source_kind,numeric_code,WX

class ReportBridgeTest(unittest.TestCase):
    def example(self):
        r=dict(STATION="12345099999",LATITUDE=30.,LONGITUDE=20.,ELEVATION=1700.)
        d=pd.DataFrame(dict(time=pd.to_datetime(["2024-01-01T00:00Z","2024-01-01T01:00Z","2024-01-01T02:00Z"],utc=True),
            LATITUDE=30.,LONGITUDE=20.,ELEVATION=1700.))
        for k in ["visibility"]+WX:
            d[k]=""
            for suffix in ("_Source_Station_ID","_Source_Code","_Report_Type","_Quality_Code"):d[k+suffix]=""
        for k in ["visibility","pres_wx_MW1"]:
            d[k+"_Source_Station_ID"]="WMO-12345"
            d[k+"_Source_Code"]="220"
            d[k+"_Report_Type"]="FM12"
            d[k+"_Quality_Code"]="1"
        d["visibility"]=[".4","8",".3"]
        d["pres_wx_MW1"]=["45","00","45"]
        d.loc[2,"pres_wx_MW1_Source_Station_ID"]="WMO-99999"
        return d,r
    def test_source_provenance_and_units(self):
        d,r=self.example()
        self.assertEqual(len(candidate(d,r,{},"legacy_qc")),0)
        q=candidate(d,r,{"WMO-12345":"WMO"},"legacy_qc")
        np.testing.assert_allclose(q.visibility_m,[400,8000,300])
        np.testing.assert_allclose(q.fog_candidate,[1.,0.,np.nan],equal_nan=True)
        self.assertIsNone(numeric_code("FG"))
        self.assertIsNone(numeric_code("99"))
        self.assertEqual(source_kind("123450-99999",r["STATION"],{}),"ISD")
    def test_conflicting_report_duplicate(self):
        d,r=self.example()
        q=candidate(d,r,{"WMO-12345":"WMO"},"legacy_qc").iloc[[0]].copy()
        z=collapse(pd.concat([q,q.assign(fog_candidate=0.)]),["time","report_type"])
        self.assertTrue(z.duplicate_conflict.iloc[0])
        self.assertTrue(z.fog_candidate.isna().all())
    def test_missing_positive_not_hidden(self):
        d,r=self.example()
        q=candidate(d,r,{"WMO-12345":"WMO"},"legacy_qc")
        old=q[["time","slot","report_type","visibility_m"]].assign(STATION=r["STATION"],fog=[1.,0.,1.],
            manual_weather_codes=["45","0","45"],automated_weather_codes="")
        m=summarize(compare(old,q,"legacy_qc","exact"))
        self.assertEqual(m["common_agreement"],1.)
        self.assertEqual(m["positive_recovery_including_unknown"],.5)
        self.assertEqual(m["new_missing_old_pos"],1)
if __name__=="__main__":unittest.main()
