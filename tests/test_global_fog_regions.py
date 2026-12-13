import unittest
import pandas as pd
from kiri.global_fog_regions import select_sites
class Regions(unittest.TestCase):
    def test_determinism_and_strata(self):
        d=pd.DataFrame(dict(station=[str(i) for i in range(12)],lon=[-121.4]*10+[-120.4]*2,lat=40.5,elevation=100.))
        a=select_sites(d,"pacific_north_america")
        b=select_sites(d.sample(frac=1,random_state=42),"pacific_north_america")
        self.assertEqual(len(a),5)
        self.assertEqual(a.station.tolist(),b.station.tolist())
        self.assertEqual(a.groupby("stratum").size().max(),3)
if __name__=="__main__":unittest.main()
