"""Synthetic ISD rows only; real observations are fetched by the workflow."""
import unittest
import numpy as np
import pandas as pd
from scripts.lee_obs_reports import wind_direction,decode

SITE=dict(station='00123499999',lat=44.,lon=-71.,elevation_m=1800.)
ROW=dict(STATION=SITE['station'],LATITUDE='44',LONGITUDE='-71',ELEVATION='1800',
         DATE='2019-02-03T12:15:00',REPORT_TYPE='FM-15',WND='360,1,N,0032,1',
         VIS='000300,1,N,1',MW1='45,1',TMP='+0050,1',DEW='+0040,1')


class StationReports(unittest.TestCase):
    def test_wind(self):
        self.assertEqual(wind_direction('360,1,N,0020,1'),0)
        self.assertEqual(wind_direction('225,5,N,0021,5'),225)
        for k in ['000,1,N,0020,1','999,1,V,0070,1','090,1,C,0000,1',
                  '090,2,N,0020,1','090,1,N,0010,3','090,1,N,9999,1','bad']:
            self.assertTrue(np.isnan(wind_direction(k)))

    def test_schedule(self):
        reports=[ROW,dict(ROW,DATE='2019-02-03T12:00:00',REPORT_TYPE='FM-16'),
                 dict(ROW,DATE='2019-02-03T12:42:00',MW1='',VIS='002000,1,N,1'),
                 dict(ROW,DATE='2019-02-03T14:00:00',MW1='41,1'),
                 dict(ROW,DATE='2019-02-03T15:01:00',LATITUDE='46')]
        d,m=decode(pd.DataFrame(reports),SITE,2019)
        self.assertEqual((len(d),d.fog.count(),m['geometry_rejected']),(8760,2,1))
        q=d[d.time.notna()].reset_index(drop=True)
        self.assertEqual(q.time.iloc[0].minute,15)
        self.assertEqual(q.fog.iloc[:2].tolist(),[1.,0.])
        self.assertEqual(q.unknown_reason.iloc[2],'ambiguous')
        self.assertEqual(q.depression_K.iloc[0],1.)
        self.assertEqual(q.wind_ms.iloc[0],3.2)
        self.assertEqual(q.wind_deg.iloc[0],0.)

    def test_weather_conflict_and_no_eligible_reports(self):
        d,m=decode(pd.DataFrame([ROW,dict(ROW,WND='090,1,N,0032,1')]),SITE,2019)
        self.assertEqual(m['conflicting_weather_rows'],2)
        self.assertEqual(d.wind_deg.count(),0)
        self.assertEqual(d.fog.count(),1)
        d,_=decode(pd.DataFrame([ROW]),SITE,2020)
        self.assertEqual(len(d),8784)
        self.assertEqual(d.fog.count(),0)
