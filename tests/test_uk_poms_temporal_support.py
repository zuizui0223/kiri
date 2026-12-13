import unittest
import pandas as pd


class WeatherPlan(unittest.TestCase):
    def test_plan_uses_dates_not_capture_or_control_eligibility(self):
        from scripts.uk_poms_temporal_support import weather_jobs
        s=pd.DataFrame({"station":["s1","s1","s2"],
            "date_parsed":pd.to_datetime(["2020-01-04","2020-01-04",None]),
            "date_valid":[True,True,False],"effort_ok":[False,True,True],
            "Apis mellifera":[0,1,1]})
        w=pd.DataFrame({"station":["s1","s2"],"lat":[51.,52.],"lon":[0.,1.],"elevation":[10.,20.]})
        jobs=weather_jobs(s,w)
        self.assertEqual([(x["station"],y) for x,y in jobs],[("s1",2019),("s1",2020)])
        s["Apis mellifera"]=None;s["effort_ok"]=False
        self.assertEqual(weather_jobs(s,w),jobs)


if __name__=="__main__":unittest.main()
