import unittest
import pandas as pd
from kiri.fog_record_denominator import contrast
class Denominator(unittest.TestCase):
    def test_denominator_reversal(self):
        # High-fog has lower focal incidence per recorder-day but higher share
        # because fewer other species are recorded per recorder-day.
        q=pd.DataFrame([dict(station="h",n=10,total=20,days=20),dict(station="l",n=20,total=100,days=20)])
        q=q.assign(group="insects",sp="a",period="early",window="annual")
        p=pd.DataFrame(dict(high=["h"],low=["l"]))
        r=contrast(q,p,"insects","a","early","annual")
        self.assertEqual(r["status"],"tested")
        self.assertGreater(r["share_difference"]["mean"],0)
        self.assertLess(r["recorder_day_difference"]["mean"],0)
        self.assertEqual(r["log_decomposition"]["positive_share_negative_focal"],1)
        q.loc[q.station.eq("h"),"n"]=0
        self.assertIsNone(contrast(q,p,"insects","a","early","annual")["log_decomposition"])
        q=q[q.station.ne("h")]
        self.assertEqual(contrast(q,p,"insects","a","early","annual")["status"],"blocked")


class QueryRegression(unittest.TestCase):
    def test_execute_actual_query(self):
        import importlib.util
        if importlib.util.find_spec("duckdb") is None:
            self.skipTest("DuckDB optional outside record-denominator workflow")
        import duckdb
        from scripts.uk_record_denominator import fetch
        w=pd.DataFrame([dict(station="high",lat=51.,lon=0.,elevation=20.,usable=True),
                        dict(station="low",lat=51.,lon=.4,elevation=20.,usable=True),
                        dict(station="unsupported",lat=51.,lon=.07,elevation=20.,usable=False)])
        d=pd.DataFrame([dict(ix=i,iy=612,dem=20.) for i in (0,4)])
        def rec(id,sp=1,name="Aphantopus hyperantus",order="Lepidoptera",family="Nymphalidae",observer="one",year=2021,month=6,day=1,lon=0.,u=25.):
            return {"gbifid":id,"specieskey":sp,"species":name,"order":order,"family":family,
                "class":"Insecta","decimallatitude":51.,"decimallongitude":lon,"coordinateuncertaintyinmeters":u,
                "recordedby":observer,"year":year,"month":month,"day":day,"datasetkey":"50c9509d-22c7-4a22-a47d-8c48425ef4a7",
                "occurrencestatus":"PRESENT","basisofrecord":"HUMAN_OBSERVATION","issue":"","establishmentmeans":""}
        rows=[rec("a"),rec("a"),rec("a2"),
              rec("m",2,"Maniola jurtina"),
              rec("moth",3,"Test moth","Lepidoptera","Noctuidae"),
              rec("fly",4,"Test fly","Diptera","Syrphidae"),
              rec("sept",month=9),
              rec("late",year=2023,lon=.4),
              rec("latefly",4,"Test fly","Diptera","Syrphidae",year=2023,lon=.4),
              rec("conflict"),rec("conflict",2,"Maniola jurtina"),
              rec("no_observer",observer=None),rec("bad_date",month=2,day=30),
              rec("bad_precision",u=501.),rec("near_unsupported",lon=.07)]
        c=duckdb.connect()
        try:
            c.register("record_fixture",pd.DataFrame(rows))
            c.register("station_table",w)
            c.register("dem_table",d)
            q=fetch(c,"record_fixture",w[w.usable])
        finally:
            c.close()
        self.assertFalse(q.duplicated(["station","period","window","grp"]).any())
        self.assertEqual(set(q.station),{"high","low"})
        def v(station,period,window,grp):
            r=q[q.station.eq(station)&q.period.eq(period)&q.window.eq(window)&q.grp.eq(grp)]
            self.assertEqual(len(r),1)
            return tuple(int(r[k].iloc[0]) for k in ("total","days","focal_a","focal_m"))
        self.assertEqual(v("high","early","annual","insects"),(5,2,2,1))
        self.assertEqual(v("high","early","jan_aug","insects"),(4,1,1,1))
        self.assertEqual(v("high","early","jan_aug","lepidoptera"),(3,1,1,1))
        self.assertEqual(v("high","early","jan_aug","nymphalidae"),(2,1,1,1))
        self.assertEqual(v("low","late","annual","insects"),(2,1,1,0))
        self.assertTrue(q.global_keys_a.eq(1).all())
        self.assertTrue(q.global_keys_m.eq(1).all())

if __name__=="__main__":unittest.main()
