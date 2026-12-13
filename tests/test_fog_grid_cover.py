import unittest
import numpy as np
import pandas as pd
from kiri.fog_grid_climate import grid_center,daily_summary,station_changes
from kiri.npms_cover_temporal import visits,cover_wide
class GridCover(unittest.TestCase):
    def test_grid(self):
        self.assertEqual(grid_center(51.12,-.12),(51.,0.))
        dates=pd.date_range("2021-01-01","2024-12-31")
        a=dict(latitude=51.,longitude=0.,utc_offset_seconds=0,daily_units={"temperature_2m_mean":"°C","precipitation_sum":"mm"},
            daily={"time":dates.strftime("%Y-%m-%d").tolist(),"temperature_2m_mean":[10.]*len(dates),"precipitation_sum":[2.]*len(dates)})
        z=daily_summary(a,51.,0.)
        self.assertEqual(len(z),4)
        self.assertEqual(z[-1]["precipitation_365day_mm"],730)
        a["daily"]["precipitation_sum"][0]=None
        with self.assertRaises(ValueError):daily_summary(a,51.,0.)
    def test_change(self):
        w=pd.DataFrame([{"station":"a","lat":51.1,"lon":-.1,"2021":.01,"2022":.02,"2023":.02,"2024":.01}])
        a=pd.DataFrame([dict(grid_lat=51.,grid_lon=0.,year=y,temperature_C=y-2010.,precipitation_daily_mm=2.) for y in range(2021,2025)])
        v=station_changes(w,a)
        self.assertAlmostEqual(v.df_early.iloc[0],.01)
        self.assertAlmostEqual(v.df_late.iloc[0],-.01)
    def test_observed_cover(self):
        s=pd.DataFrame([dict(id=str(y),location_id="x",station="a",monad="SU1234",survey_id="154",date_start=f"01/06/{y}",created_by_id="u") for y in range(2021,2025)])
        a=pd.DataFrame(dict(sample_id=s.id,caption="NPMS Habitat",text_value="Woodland"))
        v=visits(s,a);self.assertEqual(len(v),4)
        d=pd.DataFrame(dict(domin=["1","2"],midPoint=[".5","2"]))
        o=pd.DataFrame([dict(sample_id=str(y),taxonversionkey=sp,record_status="V",domin="2") for y in range(2021,2025) for sp in (["a","b"] if y!=2024 else ["a"])])
        w,_,_=cover_wide(v,o,d)
        self.assertEqual(w.sp.tolist(),["a"])
        self.assertEqual(w[2024].iloc[0],2)
if __name__=="__main__":unittest.main()
