import unittest
import numpy as np
from kiri.fog_transition import propagate
from scripts.fog_transition_benchmark import week_role
class FogTransitionTest(unittest.TestCase):
    def test_propagation_reset(self):
        p,a=propagate([.1]*4,[.7]*4,[.2]*4,[False,True,False,True])
        np.testing.assert_allclose(p,[.2,.22,.2,.22])
        np.testing.assert_equal(a,[0,1,0,1])
    def test_no_label_input(self):
        p,a=propagate([.05,.05,.05],[.8,.8,.8],[.1,.1,.1],[False,True,True])
        np.testing.assert_allclose(p,[.1,.125,.14375])
    def test_invalid_first(self):
        with self.assertRaises(ValueError):propagate([.1],[.2],[.3],[True])
    def test_roles(self):
        self.assertEqual(week_role("2021-01-01T00:00Z"),"train")
        self.assertEqual(week_role("2021-01-22T00:00Z"),"cal")
        self.assertEqual(week_role("2021-01-29T00:00Z"),"test")
if __name__=="__main__":unittest.main()
