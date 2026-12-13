import unittest
import numpy as np
from kiri.fog_transition_contrast_support import evaluate,masks,HOURS
class TransitionSupportTest(unittest.TestCase):
    def frame(self):
        t=np.arange(HOURS,dtype=float)*60
        a=dict(fog=np.zeros(HOURS),time=t,t_K=np.full(HOURS,280.),depression_K=np.ones(HOURS),wind_ms=np.ones(HOURS))
        b={k:v.copy() for k,v in a.items()}
        a["fog"][12::24]=1
        return a,b
    def test_onset_and_partition(self):
        a,b=self.frame()
        rows=evaluate(a,b)
        v={(r["prior_state"],r["weather_mode"]):r for r in rows}
        r=v["both_clear","weather_strict"]
        self.assertEqual(r["a_only"],365)
        self.assertEqual(r["b_only"],0)
        self.assertTrue(r["support_gate"] and r["event_gate"])
        self.assertEqual(v["all","all_valid"]["edges"],HOURS-1)
        self.assertEqual(v["both_fog","all_valid"]["edges"],0)
    def test_excludes_missing_or_distant_prior(self):
        a,b=self.frame()
        a["fog"][11]=np.nan
        a["t_K"][35]=290.
        state,mode=masks(a,b)
        self.assertFalse(mode["all_valid"][12])
        self.assertTrue(mode["all_valid"][36])
        self.assertFalse(mode["weather_primary"][36])
if __name__=="__main__":unittest.main()
