import unittest
import numpy as np
import pandas as pd
from scripts.physics_ml_fresh_2018 import choose,query_frame,schedule,YEAR
from scripts.fresh_global_calendar import blocks

class Fresh2018Tests(unittest.TestCase):
    def test_exclusions_and_elevation_priority(self):
        h=pd.DataFrame({"id":["low","high","blocked","known","other"],
            "LON":[10.1,10.2,14.1,20.1,24.1],"LAT":[35.1]*5,
            "ELEV(M)":[10,1700,100,100,600]})
        ban=blocks([14.1],[35.1])
        a=choose(h,{"known"},set(ban))
        self.assertEqual(set(a.id),{"high","other"})
        self.assertFalse(a.block.duplicated().any())
    def test_night_frame(self):
        p=dict(year=YEAR,schedule=schedule().astype(str).tolist(),
            sites=[{"id":"example","LON":10.1,"LAT":35.1,"ELEV(M)":1700,
                "block":blocks([10.1],[35.1])[0],"zone":"example","band":2}])
        q=query_frame(p)
        self.assertGreater(len(q),30)
        self.assertLess(len(q),192)
        self.assertTrue(q.nominal_illumination.eq("night").all())
        self.assertNotIn("fog",q)
        self.assertFalse(q.duplicated(["STATION","slot"]).any())

if __name__=="__main__":unittest.main()
