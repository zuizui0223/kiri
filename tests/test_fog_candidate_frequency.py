import unittest
import numpy as np
import pandas as pd
from kiri.fog_candidate_frequency import evaluate,pair_values

class CandidateFrequency(unittest.TestCase):
    def fixture(self):
        p=pd.DataFrame(dict(high=[f"h{i}" for i in range(6)],low=[f"l{i}" for i in range(6)],pair_id=[str(i) for i in range(6)]))
        rows=[]
        for k in pd.concat([p.high,p.low]):
            # Share is larger at high fog, but focal per day smaller.
            n=10 if k.startswith("h") else 20
            rows.extend([dict(station=k,sp="1",n=n),dict(station=k,sp="2",n=10 if k.startswith("h") else 20)])
            if k.startswith("l"):
                rows.extend([dict(station=k,sp=str(s),n=20) for s in (3,4,5)])
        q=pd.DataFrame(rows)
        e=pd.DataFrame(dict(station=pd.concat([p.high,p.low]).tolist(),days=20))
        v=pair_values(p,q,e,"1")
        old=pd.DataFrame([dict(sp="1",species_name="test",original_direction=1,historical_mean=v[0].mean(),subset_mean=v[0].mean(),
            historical_informative_pairs=6,subset_informative_pairs=6)])
        return p,q,e,old
    def test_frequency_reversal(self):
        p,q,e,old=self.fixture()
        r,s=evaluate(p,q,q,q,e,e,old)
        self.assertEqual(s["full_support_rows"],1)
        self.assertFalse(r[0]["frequency_direction_retained"])
        self.assertEqual(r[0]["historical"]["same_pair_share_aligned_frequency_opposite"],6)
        self.assertAlmostEqual(r[0]["historical"]["log_decomposition"]["share"],
            r[0]["historical"]["log_decomposition"]["focal"]-r[0]["historical"]["log_decomposition"]["denominator"])
    def test_partial_day_support(self):
        p,q,e,old=self.fixture()
        q.loc[q.station.eq("h0"),"n"]=9
        q=pd.concat([q,pd.DataFrame([dict(station="h0",sp="3",n=9)])],ignore_index=True)
        e.loc[e.station.eq("h0"),"days"]=9
        v=pair_values(p,q,e,"1")
        old["historical_mean"]=v[0].mean();old["subset_mean"]=v[0].mean()
        r,s=evaluate(p,q,q,q,e,e,old)
        self.assertEqual(s["day_supported_pairs"],5)
        self.assertEqual(r[0]["status"],"blocked")

class QueryFixture(unittest.TestCase):
    def test_original_observer_split_and_group_days(self):
        import importlib.util
        if importlib.util.find_spec("duckdb") is None:self.skipTest("optional DuckDB")
        import duckdb
        from scripts.uk_candidate_frequency import fetch
        def rec(key,sp,obs,year,kingdom="Animalia",taxclass="Insecta",phylum="Arthropoda"):
            return {"gbifid":key,"datasetkey":"50c9509d-22c7-4a22-a47d-8c48425ef4a7","specieskey":sp,"species":"taxon"+str(sp),
                "phylum":phylum,"kingdom":kingdom,"class":taxclass,"order":"Lepidoptera","decimallatitude":51.,
                "decimallongitude":0.,"coordinateuncertaintyinmeters":20.,"recordedby":obs,"year":year,"month":6,"day":1,
                "occurrencestatus":"PRESENT","basisofrecord":"HUMAN_OBSERVATION","issue":"","establishmentmeans":""}
        rows=[rec("old",10,"alice",2022,"Plantae","Magnoliopsida","Tracheophyta"),
            rec("return",1," ALICE ",2026),rec("new1",1,"bob",2026),rec("new2",1,"bob",2026),rec("new3",2,"bob",2026)]
        c=duckdb.connect()
        try:
            c.register("fixture",pd.DataFrame(rows));c.register("station_table",pd.DataFrame([dict(station="s",lat=51.,lon=0.,elevation=10.,usable=True)]))
            c.register("dem_table",pd.DataFrame([dict(ix=0,iy=612,dem=10.)]))
            x=fetch(c,"fixture","british_isles")
        finally:c.close()
        q=x[x.cohort.eq("new_string")]
        self.assertEqual(int(q[q.is_group_total.eq(1)].n.iloc[0]),1)
        self.assertEqual(int(q[q.is_group_total.eq(0)].n.sum()),2)
        self.assertEqual(set(x.cohort),{"new_string","returning_string"})
if __name__=="__main__":unittest.main()
