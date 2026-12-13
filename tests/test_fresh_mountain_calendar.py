import unittest
import pandas as pd
from scripts.fresh_mountain_calendar import choose,schedule
class TestMountainCalendar(unittest.TestCase):
    def test_fixed_dates(self):
        x=schedule()
        self.assertEqual(len(x),384)
        self.assertFalse(x.has_duplicates)
        self.assertTrue((x.year==2018).all())
    def test_metadata_only(self):
        h=pd.DataFrame({"id":["low","high","other","excluded"],"LON":[10.1,10.2,14.,20.],"LAT":[48.1,48.2,48.1,48.1],"ELEV(M)":[100,1800,900,2500]})
        z=choose(h,{"excluded"},set())
        self.assertEqual(set(z.id),{"high","other"})
        self.assertFalse(z.block.duplicated().any())
if __name__=="__main__":unittest.main()
