import unittest
import numpy as np
from kiri.transition_prior import prior_offset,shift_odds,offsets_from_summary
class TransitionPriorTest(unittest.TestCase):
    def test_prior_maps(self):
        x=prior_offset(.02,.01)
        self.assertAlmostEqual(float(shift_odds(.02,x)),.01)
        np.testing.assert_allclose(shift_odds([0.,1.],x),[0.,1.])
    def test_monotonic(self):
        p=np.array([.00001,.01,.3,.9])
        q=shift_odds(p,-.8)
        self.assertTrue(np.all(np.diff(q)>0))
        self.assertTrue(np.all(q<p))
    def test_degenerate(self):
        with self.assertRaises(ValueError):prior_offset(0.,.1)
        with self.assertRaises(ValueError):shift_odds([-.1],0.)
    def test_counts(self):
        s={"train":{"n":100,"fog":7},"cal":{"n":100,"fog":14},"transition_fit_roles":{
          "0":{"train":{"n":90,"fog":2},"cal":{"n":80,"fog":3}},
          "1":{"train":{"n":10,"fog":5},"cal":{"n":20,"fog":11}}}}
        d=offsets_from_summary(s)
        self.assertAlmostEqual(d["q01"]["training_prior"],2/90)
        self.assertAlmostEqual(d["baseline"]["calibration_prior"],.14)
        s["train"]["n"]=101
        with self.assertRaises(ValueError):offsets_from_summary(s)
if __name__=="__main__":unittest.main()
