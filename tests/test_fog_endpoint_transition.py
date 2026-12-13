import unittest
import numpy as np
from kiri.fog_endpoint_transition import valid_edges,measure,HOURS
class EndpointTransitionTest(unittest.TestCase):
    def frame(self):
        t=np.arange(HOURS)*60.
        a=dict(time=t,fog=np.zeros(HOURS));b=dict(time=t.copy(),fog=np.zeros(HOURS))
        a["fog"][12::24]=1;a["fog"][13::24]=1;b["fog"][12::24]=1
        return a,b
    def test_identity(self):
        a,b=self.frame();z=measure(a,b,1,valid_edges(a,b,1))
        self.assertEqual(z["edges"],HOURS-1)
        self.assertEqual(z["a_onset"],365);self.assertEqual(z["b_onset"],365)
        m=z["metrics"];self.assertAlmostEqual(m["current"]["delta"],m["onset_flow"]["delta"]+m["retained_flow"]["delta"])
        self.assertAlmostEqual(m["current"]["delta"],sum(m[k]["delta"] for k in ("formation_component","retention_component","prior_state_component")))
        self.assertTrue(m["q11"]["gate"])
    def test_three_hour_reporting(self):
        a,b=self.frame()
        for z in (a,b):
            z["fog"][np.arange(HOURS)%3!=0]=np.nan
        self.assertEqual(valid_edges(a,b,1).sum(),0)
        self.assertEqual(valid_edges(a,b,3).sum(),HOURS//3-1)
        z=measure(a,b,1,valid_edges(a,b,1));self.assertFalse(z["metrics"]["q01"]["gate"])
if __name__=="__main__":unittest.main()
