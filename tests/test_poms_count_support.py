import unittest
import pandas as pd
from kiri.poms_count_support import prepare,CONTROL
import kiri.poms_count_support as support
class CountSupport(unittest.TestCase):
    def test_same_day_traps_do_not_create_independent_visits(self):
        d=pd.DataFrame({"station":["s1","s1","s1","s2","s2"],
            "x1km_square":["grid1","grid1","grid1","grid2","grid2"],
            "date_parsed":pd.to_datetime(["2022-06-01","2022-06-01","2022-07-01","2022-06-01",None]),
            "date_valid":[True,True,True,True,False],"Apis mellifera":[1,2,0,0,1]})
        self.assertTrue(hasattr(support,"visit_units"),"Support report must count visits as well as trap samples")
        r=support.visit_units(d,"Apis mellifera")
        self.assertEqual(r,{"dated_samples":4,"monad_date_visits":3,"station_date_units":3,
            "positive_monad_date_visits":1,"positive_station_date_units":1})

    def test_unlinked_flower_rows_are_audited_without_inventing_samples(self):
        s=pd.DataFrame([dict(sample_id=k,year="2022",date="01/06/2022",trap_active_from="10:00",trap_active_to="16:00",
            trap_disturbed="no",bees="0",hoverflies="0",**{c:"1" for c in CONTROL}) for k in ("a","b")])
        i=pd.DataFrame(columns=["sample_id","occurrence_id","year","family","count","taxon_aggregated","taxon_standardised","taxon_source"])
        f=pd.DataFrame([dict(sample_id=k,occurrence_id=oid,year=year,total_floral_units="4",floral_unit="flower",taxon_source="Plant")
            for k,oid,year in [("a","f1","2022"),("orphan","f2","2017")]])
        try:
            d,r=prepare(s,i,f)
        except ValueError as exc:
            self.fail("An unlinked flower record must be counted and excluded, not abort linked samples: "+str(exc))
        self.assertEqual(list(d.sample_id),["a","b"])
        self.assertEqual(list(d.flower_complete),[True,False])
        self.assertEqual(r["flowers"],2)
        self.assertEqual(r["linked_flower_rows"],1)
        self.assertEqual(r["unlinked_flower_rows"],1)
        self.assertEqual(r["unlinked_flower_samples"],1)
        self.assertEqual(r["unlinked_flower_year_counts"],{"2017":1})
        self.assertTrue(d["Apis mellifera"].eq(0).all())

    def test_reconciliation_not_absence(self):
        s=pd.DataFrame([dict(sample_id=k,year="2022",date="01/06/2022",trap_active_from="10:00",trap_active_to="16:00",
            trap_disturbed="no",bees=b,hoverflies="0",**{c:"1" for c in CONTROL}) for k,b in [("a","1"),("b","0"),("c","2")]])
        i=pd.DataFrame([dict(sample_id="a",occurrence_id="1",year="2022",family="Apidae",count="1",
            taxon_aggregated="Apis mellifera",taxon_standardised="Apis mellifera",taxon_source="Apis mellifera")])
        f=pd.DataFrame([dict(sample_id="a",occurrence_id="f",year="2022",total_floral_units="4",floral_unit="flower",taxon_source="Plant")])
        d,r=prepare(s,i,f)
        self.assertEqual(d["Apis mellifera"].iloc[0],1)
        self.assertEqual(d["Apis mellifera"].iloc[1],0)
        self.assertTrue(pd.isna(d["Apis mellifera"].iloc[2]))
        self.assertFalse(d.flower_complete.iloc[1])
        self.assertEqual(r["effort_valid"],3)
if __name__=="__main__":unittest.main()
