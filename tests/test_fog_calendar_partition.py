import unittest
import numpy as np
from kiri.fog_calendar_partition import evaluate,weights,HOURS
class CalendarPartitionTest(unittest.TestCase):
    def test_exact_partition(self):
        t=np.arange(HOURS)*60.
        a=dict(fog=np.ones(HOURS),time=t,visibility=np.full(HOURS,300.))
        b=dict(fog=np.zeros(HOURS),time=t,visibility=np.full(HOURS,10000.))
        sun=np.tile(np.repeat([-20.,20.],12),365)
        r=evaluate(a,b,sun,sun)
        x={(z["basis"],z["partition"],z["category"]):z for z in r}
        self.assertEqual(len(r),40)
        self.assertAlmostEqual(x["known_fog","annual","all"]["fog_contribution"],1.)
        self.assertAlmostEqual(x["known_fog","solar","day"]["fog_contribution"],.5)
        self.assertAlmostEqual(x["known_fog","solar","night"]["fog_conditional"],1.)
        self.assertFalse(x["known_fog","solar","other"]["conditional_gate"])
        self.assertAlmostEqual(x["valid_visibility","annual","all"]["lower_contribution"],1.)
    def test_missing(self):
        m=np.ones(HOURS,bool);m[:31*24]=False
        w,n=weights(m)
        self.assertIsNone(w);self.assertEqual(n,0)
    def test_unknown_low_visibility(self):
        t=np.arange(HOURS)*60.
        a=dict(fog=np.ones(HOURS),time=t,visibility=np.full(HOURS,300.))
        b=dict(fog=np.full(HOURS,np.nan),time=t,visibility=np.full(HOURS,300.))
        sun=np.full(HOURS,-20.)
        r=evaluate(a,b,sun,sun);x=next(z for z in r if z["basis"]=="valid_visibility" and z["partition"]=="annual")
        self.assertAlmostEqual(x["lower_contribution"],0.)
        self.assertAlmostEqual(x["upper_contribution"],1.)
if __name__=="__main__":unittest.main()
