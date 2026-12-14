import unittest
import numpy as np
import pandas as pd
from scripts.physics_ml_ghcnh_tagged_bridge import suffix_code,normalize,select,pair,hourly_rates
from scripts.physics_ml_ghcnh_report_bridge import candidate,WX
from scripts.fresh_global_calendar import blocks

class TaggedBridgeTest(unittest.TestCase):
    def test_lexical_only(self):
        for x,y in [("FG:45","45"),("FG:30","30"),("+SN:73","73"),("DZ:01","1"),("45","45"),
                    ("FG:99","FG:99"),("FG:45.0","FG:45.0"),("FG:45:30","FG:45:30"),("FG","FG")]:
            self.assertEqual(suffix_code(x),y)
        d=pd.DataFrame({k:["FG:45"] for k in WX})
        d["pres_wx_AU1"]="FZFG:2"
        a=normalize(d)
        self.assertEqual(a.pres_wx_AU1.iloc[0],"FZFG:2")
        self.assertEqual(d[WX[0]].iloc[0],"FG:45")
    def test_holdout_blocks(self):
        a=pd.DataFrame(dict(STATION=["a","b","c","d"],GHCN_ID=["A","B","C","D"],metadata_matches=1,
          LONGITUDE=[10.1,10.2,14.1,14.2],LATITUDE=[20.1]*4,ELEVATION=[1500.,2000.,500.,1700.]))
        p=a.iloc[[0]].copy();p["block"]=blocks(p.LONGITUDE,p.LATITUDE)
        q=select(a,p)
        self.assertEqual(q.STATION.tolist(),["d"])
    def test_exact_and_hourly_missingness(self):
        r=dict(STATION="12345099999",LATITUDE=30.,LONGITUDE=20.,ELEVATION=1700.)
        t=pd.to_datetime(["2024-01-01T00:00Z","2024-01-01T01:00Z","2024-01-01T02:00Z"],utc=True)
        d=pd.DataFrame(dict(time=t[1:],LATITUDE=30.,LONGITUDE=20.,ELEVATION=1700.))
        for k in ["visibility"]+WX:
            d[k]=""
            for s in ("_Source_Station_ID","_Source_Code","_Report_Type","_Quality_Code"):d[k+s]=""
        for k in ("visibility","pres_wx_MW1"):
            d[k+"_Source_Station_ID"]="WMO-12345";d[k+"_Source_Code"]="220"
            d[k+"_Report_Type"]="FM12";d[k+"_Quality_Code"]="1"
        d["visibility"]=[".4","8"];d["pres_wx_MW1"]=["FG:45","00"]
        a=normalize(d)
        n=candidate(a,r,{"WMO-12345":"WMO"},"legacy_qc")
        o=pd.DataFrame(dict(STATION=r["STATION"],time=t[:2],slot=t[:2],report_type="FM12",fog=1.,visibility_m=400.))
        j=pair(o,n,"exact")
        self.assertEqual(int(j.tp.sum()),1)
        self.assertEqual(int(j.new_missing_old_pos.sum()),1)
        r0=hourly_rates(o,n,r)
        self.assertEqual(r0["old_only_positive"],1)
        self.assertEqual(r0["new_only_known"],1)
if __name__=="__main__":unittest.main()
