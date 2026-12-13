import unittest
import pandas as pd
from scripts.physics_ml_fresh_vertical_2016 import choose,frame
from scripts import physics_ml_fresh_2018 as base

class FreshVerticalTest(unittest.TestCase):
    def test_exclusion_and_schedule(self):
        h=pd.DataFrame({"id":["a","b","c","d"],"LON":[10.1,10.2,14.1,18.1],
            "LAT":[45.1]*4,"ELEV(M)":[20.,1800.,500.,300.]})
        q=choose(h,{"c"},set())
        self.assertEqual(set(q.id),{"b","d"})
        base.YEAR=2016
        p={"year":2016,"schedule":base.schedule().astype(str).tolist(),"sites":q.to_dict("records")}
        z=frame(p)
        self.assertTrue(z.slot.dt.year.eq(2016).all())
        self.assertTrue(z.nominal_illumination.eq("night").all())
        self.assertFalse(z.duplicated(["STATION","slot"]).any())

if __name__=="__main__":unittest.main()
