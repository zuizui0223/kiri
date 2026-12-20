import unittest
import pandas as pd
from kiri.station_pair_design import choose_pairs,distance_km
class Test(unittest.TestCase):
    def test_geometry(self):
        h=pd.DataFrame(dict(id=["a","b","c","d"],LON=[-80.1,-79.99,-80.09,-80.02],LAT=[40.01,40.01,40.01,40.01],
            elevation_m=[10.,12.,11.,500.],block=["x"]*4))
        p,n=choose_pairs(h)
        self.assertEqual(n,1);self.assertEqual(len(p),1)
        self.assertGreaterEqual(p[0]["distance_km"],4)
        self.assertLessEqual(p[0]["elevation_difference_m"],100)
        self.assertEqual(choose_pairs(h.sample(frac=1,random_state=4))[0],p)
    def test_distance(self):
        self.assertAlmostEqual(distance_km(0,0,0,0),0)
if __name__=="__main__":unittest.main()
