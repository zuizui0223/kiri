import unittest
import pandas as pd
from kiri.poms_count_support import prepare,CONTROL
class CountSupport(unittest.TestCase):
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
