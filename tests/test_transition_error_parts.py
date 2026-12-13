import unittest
import numpy as np
from kiri.transition_error_parts import decompose,weighted_summary
class TransitionErrorPartsTest(unittest.TestCase):
    def test_initial_bias_only(self):
        q=weighted_summary(np.array([.8,.4]),np.array([1.,0.]),np.array([1,0]),np.array([1,0]))
        self.assertAlmostEqual(q["means"]["continuation_term"],0.)
        self.assertAlmostEqual(q["signed_joint_error"],-.1)
    def test_continuation_bias_only(self):
        q=weighted_summary(np.array([1.,0.]),np.array([.8,.2]),np.array([1,0]),np.array([0,1]))
        self.assertAlmostEqual(q["means"]["initial_term"],0.)
        self.assertAlmostEqual(q["means"]["continuation_term"],.4)
    def test_identity_and_zero_starts(self):
        q=decompose([.2,.4],[.5,.6],[0,1],[1,0])
        np.testing.assert_allclose(q["initial_term"]+q["continuation_term"],q["joint_prediction"]-q["joint_observed"])
        np.testing.assert_allclose(q["initial_symmetric"]+q["continuation_symmetric"],q["joint_prediction"]-q["joint_observed"])
        self.assertIsNone(weighted_summary([.1],[.2],[0],[1])["observed_continuation_given_observed_start"])
    def test_unknown_rejected(self):
        with self.assertRaises(ValueError):decompose([.1],[.2],[np.nan],[1])
if __name__=="__main__":unittest.main()
