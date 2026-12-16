import unittest
import numpy as np
from scripts.fog_gaps import measure, deficit


class GapTests(unittest.TestCase):
    def run_case(self,y,t=None,v=None):
        n=len(y)
        return measure(np.array(y,float),np.ones(n) if v is None else v,
                       np.arange(n)*60 if t is None else t)

    def test_missing(self):
        d=self.run_case([1]+[0]*40+[None]+[0]*31+[1])
        self.assertEqual((d['max_lo'],d['max_hi'],d['bounded']),(40,72,0))
        self.assertEqual((d['after72_lo'],d['after72_hi']),(0,1))

    def test_edges(self):
        d=self.run_case([0]*4+[1]+[0]*72+[1,0])
        self.assertEqual((d['bounded'],d['median_bounded'],d['exits72']),(1,72,1))
        self.assertEqual((d['v10_lo'],d['v15_hi']),(1,0))

    def test_clock(self):
        self.assertEqual(self.run_case([1,0,0,1],np.array([0,60,151,200]))['bounded'],0)

    def test_unknown(self):
        d=self.run_case([None]*80,v=np.full(80,np.nan))
        self.assertEqual((d['max_lo'],d['max_hi'],d['v10_lo'],d['v10_hi']),(0,80,0,9))

    def test_vpd(self):
        self.assertAlmostEqual(deficit(293.15,283.15),1.110,places=3)
        self.assertEqual(deficit(293.15,293.35),0)

    def test_follow(self):
        import pandas as pd
        from scripts.gap_follow import follow
        slots=pd.date_range('2023-01-01',periods=32,freq='h',tz='UTC')
        d=pd.DataFrame(dict(slot=slots,time=slots,t_K=290.,td_K=290.,fog=0.))
        d.loc[0,'fog']=1
        d.loc[2:7,'td_K']=280.
        m=follow(d,6)
        self.assertEqual(m['matched'],1)
        self.assertAlmostEqual(m['delta'],deficit(290.,280.))
        d.loc[31,'td_K']=np.nan
        self.assertEqual(follow(d,6)['matched'],0)
