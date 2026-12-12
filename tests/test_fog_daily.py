import unittest
import numpy as np
import pandas as pd
from kiri.fog_daily import decode_weather,daily,match_days,evaluate
class Daily(unittest.TestCase):
    def test_decode(self):
        self.assertEqual(decode_weather("TMP","+0123,1"),12.3)
        self.assertEqual(decode_weather("WND","090,1,N,0025,1"),2.5)
        self.assertTrue(np.isnan(decode_weather("TMP","+9999,1")))
        self.assertTrue(np.isnan(decode_weather("WND","090,1,N,0025,3")))
    def test_daily(self):
        d=pd.DataFrame(dict(slot=pd.to_datetime(["2024-06-01T00:00Z","2024-06-01T06:00Z",
            "2024-06-02T00:00Z","2024-06-02T06:00Z","2024-06-03T00:00Z"],utc=True),
            fog=[1.,0.,0.,0.,1.],visibility_m=[400,10000,10000,10000,500],
            temperature_C=20.,dewpoint_C=18.,wind_ms=2.,weather_code_available=True))
        q=daily(d,2024)
        self.assertEqual(q.fog.tolist(),[1,0])
    def test_no_date_reuse(self):
        d=pd.DataFrame(dict(station="x",day=["2024-06-03","2024-06-04","2024-06-05"],
            fog=[1,0,1],temperature=20.,wind=2.,depression=1.))
        self.assertEqual(len(match_days(d)),1)
    def test_synthetic_projection(self):
        sites=[];weather=[];counts=[]
        for i in range(24):
            st=str(i);sites.append(dict(station=st,region=str(i//2),split="discovery" if i<12 else "validation"))
            for j,(a,b) in enumerate([(3,4),(10,11),(17,18),(24,25)]):
                for day,fog in [(a,1),(b,0)]:
                    d=f"2024-06-{day:02d}"
                    weather.append(dict(station=st,day=d,fog=fog,temperature=20.,wind=2.,depression=1.))
                    for sp,n in [("pos",8 if fog else 2),("neg",2 if fog else 8),("mid",5),(f"rare{i}",1)]:
                        counts.append(dict(station=st,day=d,sp=sp,n=n))
        r,_=evaluate(pd.DataFrame(counts),pd.DataFrame(weather),pd.DataFrame(sites))
        self.assertEqual(r["status"],"tested",r)
        self.assertTrue(r["positive_community_projection"],r)
        self.assertGreater(r["cosine"],.8)
if __name__=="__main__":unittest.main()
