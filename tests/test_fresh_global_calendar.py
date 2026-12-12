import unittest
import pandas as pd
from scripts.fresh_global_calendar import choose,blocks,zones,schedule
class FreshGlobalCalendarTests(unittest.TestCase):
    def test_schedule(self):
        t=schedule()
        self.assertEqual(len(t),192);self.assertEqual(len(t.normalize().unique()),48)
        self.assertTrue((t.year==2019).all())
        self.assertFalse(t.has_duplicates)
    def test_metadata_only_selection(self):
        h=pd.DataFrame({"id":["a","b","c","d","e","f"],"LON":[20.1,20.2,24.1,28.1,-80.,35.],"LAT":[10.]*4+[40.,10.],"ELEV(M)":[100,100,200,300,400,600]})
        blocked=blocks([28.1],[10.])[0]
        q=choose(h,{"c"},{blocked})
        self.assertEqual(len(q),2)
        self.assertIn("f",set(q.id))
        self.assertTrue(set(q.id)&{"a","b"})
        self.assertFalse(set(q.id)&{"c","d","e"})
        self.assertEqual(set(q.id),set(choose(h.sample(frac=1,random_state=2),{"c"},{blocked}).id))
    def test_antimeridian(self):
        self.assertEqual(blocks([-180.],[90.]),blocks([180.],[90.]))
        self.assertEqual(zones([-180.],[90.]),zones([180.],[90.]))
if __name__=="__main__":unittest.main()
