import unittest
import pandas as pd
from kiri.ris_fog_support import unique_keys,site_ids,summarize_focal
class RIS(unittest.TestCase):
    def test_keys(self):
        q=pd.DataFrame(dict(site=["1","1","2","2",None],year=[2015]*5,value=[1,1,2,3,4]))
        d,r=unique_keys(q,["site","year"])
        self.assertEqual(len(d),1);self.assertEqual(r["conflicting_rows"],2)
        self.assertEqual(site_ids(pd.Series(["001","12.0","abc"])).iloc[:2].tolist(),["1","12"])
    def test_absent_row_is_not_zero(self):
        c=pd.DataFrame(dict(site=["1","1","2"],year=[2015,2016,2015],species=["Tyria jacobaeae"]*3,value=[0.,2.,1.]))
        v=pd.DataFrame(dict(site=["1","1","2","2"],year=[2015,2016,2015,2016],completeness=["x"]*4))
        g=pd.DataFrame(dict(site=["1","2"],station=["a","a"]))
        w=pd.DataFrame(dict(station=["a","a"],year=[2015,2016]))
        r=summarize_focal(c,v,g,w)[0]
        self.assertEqual(r["explicit_zero_rows"],1)
        self.assertEqual(r["both_2015_2016_explicit_sites"],1)
        self.assertEqual(r["historical_weather_rows"],3)
if __name__=="__main__":unittest.main()
