import unittest
import pandas as pd
from scripts.probability_calendar_panel import schedule,choose
from scripts.satellite_station_panel import block,heldout
class ProbabilityPanelTest(unittest.TestCase):
    def test_calendar(self):
        t=schedule()
        self.assertEqual(len(t),192)
        self.assertEqual(len(t.normalize().unique()),48)
        self.assertTrue((t.year==2020).all())
        self.assertFalse(t.has_duplicates)
    def test_outcome_blind_heldout_cap(self):
        x,y=next((x,y) for x in range(-104,-66,2) for y in range(26,49,2) if heldout(block(x+.1,y+.1)))
        d=pd.DataFrame({"id":[str(i) for i in range(20)],"LON":[x+.1]*20,"LAT":[y+.1]*20,"ELEV(M)":[100]*20})
        a=choose(d);b=choose(d.sample(frac=1,random_state=1))
        self.assertEqual(len(a),8);self.assertEqual(set(a.id),set(b.id))
        self.assertTrue(a.block.map(heldout).all())
if __name__=="__main__":unittest.main()
