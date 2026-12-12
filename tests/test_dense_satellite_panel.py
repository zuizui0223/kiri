import unittest
import pandas as pd
from scripts.dense_satellite_panel import choose_sites,fixed_schedule,mixed_pairs,challenge_groups,eligible_pairs,support
class TestDensePanel(unittest.TestCase):
    def test_metadata_no_alias_or_singleton(self):
        h=pd.DataFrame(dict(id=["A","B","C","D"],LAT=[35.01,35.01001,35.03,36.],LON=[-80.]*4))
        d=choose_sites(h)
        self.assertEqual(len(d),2)
        self.assertIn("C",set(d.id))
        self.assertNotIn("D",set(d.id))
    def test_fixed(self):
        s=fixed_schedule()
        self.assertEqual(len(s),384)
        self.assertEqual(len(s.normalize().unique()),48)
    def test_challenge(self):
        t=pd.to_datetime(["2021-01-03T12:00Z"]*3+["2021-01-03T15:00Z"]*3)
        d=pd.DataFrame(dict(slot=t,time=t,STATION=["A","B","C"]*2,day=["2021-01-03"]*6,
            fog=[1,0,0,0,1,0],LATITUDE=[35.01,35.03,35.04]*2,LONGITUDE=[-80.]*6,ELEVATION=[10.,20.,30.]*2,block=["-40:17"]*6))
        p=eligible_pairs(d)
        self.assertEqual(len(p),4)
        q=challenge_groups(p)
        self.assertEqual(len(q),1)
        negatives=d[d.fog.eq(0)].copy();negatives["visibility_m"]=5000.
        pp=mixed_pairs(negatives)
        self.assertEqual(len(pp),0)
        self.assertFalse(support(negatives,pp)["passes_pair_support"])
        self.assertEqual(len(challenge_groups(pp)),0)
if __name__=="__main__":unittest.main()
