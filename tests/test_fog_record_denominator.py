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
if __name__=="__main__":unittest.main()
