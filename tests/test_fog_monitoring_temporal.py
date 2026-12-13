import unittest
import numpy as np
import pandas as pd
from kiri.fog_monitoring_temporal import common_daily_weather,screen,YEARS
class Temporal(unittest.TestCase):
    def test_rain_flags(self):
        d={y:pd.DataFrame(dict(DATE=pd.date_range(f"{y}-01-01",f"{y}-12-31").strftime("%Y-%m-%d"),TEMP=50.,TEMP_ATTRIBUTES=4,PRCP=.1,PRCP_ATTRIBUTES="G")) for y in YEARS}
        r,w=common_daily_weather(d);self.assertEqual(r["common_days"],365)
        self.assertAlmostEqual(w[2021]["temperature"],10)
        self.assertAlmostEqual(w[2021]["rain_daily"],2.54)
        d[2022].loc[:99,"PRCP_ATTRIBUTES"]="I"
        self.assertIsNone(common_daily_weather(d)[1])
    def test_temporal_signal(self):
        rng=np.random.default_rng(41);n=60
        x=rng.normal(size=(n,3));z=x*.8
        d=pd.DataFrame(dict(sp="s",station=[str(i) for i in range(n)],block=[str(i//5) for i in range(n)],
            early=x[:,2]*2+x[:,0]*.1,late=z[:,2]*2+z[:,0]*.1,
            dt_early=x[:,0],dr_early=x[:,1],df_early=x[:,2],dt_late=z[:,0],dr_late=z[:,1],df_late=z[:,2]))
        r=screen(d);self.assertEqual(r["status"],"tested",r)
        self.assertTrue(r["temporal_fog_index_signal"],r)
if __name__=="__main__":unittest.main()
