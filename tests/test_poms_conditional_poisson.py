"""Conditional Poisson likelihood contracts, using synthetic data only."""
import json
import unittest

import numpy as np

try:
    from kiri import poms_conditional_poisson as cp
except ImportError:
    cp = None


class ConditionalPoisson(unittest.TestCase):
    def setUp(self):
        self.assertIsNotNone(cp, "Implement the frozen conditional likelihood engine")

    def test_constant_positive_group_retained_and_offset_recovered(self):
        y = np.array([1., 1.])
        x = np.array([[0.], [1.]])
        fit = cp.fit_conditional(y, x, ["private_group"]*2, [0., np.log(2.)], profile=True)
        self.assertEqual(fit["status"], "finite_mle")
        self.assertAlmostEqual(fit["coef"][0], -np.log(2.), places=6)
        self.assertAlmostEqual(fit["rate_ratio_per_1pp"], 0.5, places=6)
        self.assertEqual(fit["support"]["constant_positive_groups_retained"], 1)
        self.assertEqual(fit["support"]["informative_groups"], 1)
        self.assertEqual(len(fit["profile"]), 7)
        self.assertNotIn("private_group", json.dumps(fit, allow_nan=False))

    def test_only_zero_total_and_singleton_groups_are_dropped(self):
        y = np.array([0., 0., 1., 1., 2.])
        x = np.array([[0.], [1.], [0.], [1.], [100.]])
        groups = ["zero", "zero", "positive", "positive", "singleton"]
        expected = [False, False, True, True, False]
        self.assertEqual(cp.informative_mask(y, x, groups).tolist(), expected)
        fit = cp.fit_conditional(y, x, groups, [0., 0., 0., np.log(2.), 0.], profile=False)
        self.assertEqual(fit["status"], "finite_mle")
        self.assertAlmostEqual(fit["coef"][0], -np.log(2.), places=6)
        self.assertEqual(fit["support"]["zero_total_groups"], 1)
        self.assertEqual(fit["support"]["positive_singleton_groups"], 1)
        self.assertEqual(fit["support"]["informative_rows"], 2)

    def test_no_informative_groups_and_within_group_rank_failure(self):
        empty = cp.fit_conditional([0., 0.], [[0.], [1.]], [0, 0], [0., 0.])
        self.assertEqual(empty["status"], "no_informative_groups")
        # A covariate may vary between groups while being unidentified within them.
        rank = cp.fit_conditional([1., 1., 1., 2.], [[0.], [0.], [1.], [1.]],
                                  [0, 0, 1, 1], np.zeros(4))
        self.assertEqual(rank["status"], "rank_deficient")
        constant = cp.fit_conditional([1., 1., 2., 1.], [[0., 1.], [1., 1.], [2., 1.], [3., 1.]],
                                      [0, 0, 1, 1], np.zeros(4))
        self.assertEqual(constant["status"], "rank_deficient")

    def test_complete_and_quasi_separation_have_no_finite_estimate(self):
        for y, x in [([0., 2.], [[0.], [1.]]),
                     ([1., 1., 0.], [[0.], [0.], [1.]])]:
            with self.subTest(y=y):
                fit = cp.fit_conditional(y, x, [0]*len(y), np.zeros(len(y)))
                self.assertEqual(fit["status"], "no_finite_mle")
                self.assertLess(fit["separation"]["objective"], 0.)
                self.assertNotIn("coef", fit)

    def test_numerically_infeasible_recession_direction_is_not_separation(self):
        # The observed point is strictly inside the triangle of zero-count
        # alternatives: weights ((1-eps)/2, (1-eps)/2, eps) are all positive.
        # A finite MLE therefore exists. HiGHS can drop the tiny coefficient
        # and propose a direction violating an original constraint by eps.
        eps = 1e-9
        x = np.array([[0., eps], [-1., 0.], [1., 0.], [0., 1.]])
        fit = cp.fit_conditional([2., 0., 0., 0.], x, [0]*4, np.zeros(4), profile=False)
        self.assertEqual(fit["design"]["rank"], 2)
        self.assertTrue(fit["null_information"]["positive_definite"])
        self.assertEqual(fit["status"], "separation_check_failed")
        self.assertGreater(fit["separation"]["maximum_constraint"], 0.)
        self.assertNotIn("coef", fit)

    def test_finite_multivariable_fit_has_verified_curvature_and_profile(self):
        x = np.tile([[-1., 0.], [0., 1.], [1., -1.], [0., 0.]], (2, 1))
        y = np.array([2., 1., 3., 1., 1., 2., 1., 2.])
        fit = cp.fit_conditional(y, x, [0]*4+[1]*4, np.log([5., 6., 7., 6.]*2),
                                  feature_names=["fog_per_1pp", "control"], profile=True)
        self.assertEqual(fit["status"], "finite_mle")
        self.assertEqual(fit["design"]["rank"], 2)
        self.assertGreater(fit["information"]["fog_schur_information"], 0.)
        self.assertTrue(fit["optimization"]["starts_agree"])
        self.assertLess(fit["optimization"]["maximum_scaled_score"], 1e-7)
        self.assertEqual(len(fit["profile"]), 7)
        self.assertTrue(all(p["status"] == "finite_profile" for p in fit["profile"]))
        self.assertTrue(all(p["relative_loglike"] <= 1e-7 for p in fit["profile"]))
        json.dumps(fit, allow_nan=False)

    def test_analytic_score_and_hessian_match_numerical_derivatives(self):
        x = np.array([[-1., 0.], [0., 1.], [1., -1.], [0., 0.]])
        y = np.array([2., 1., 3., 1.])
        groups = [0, 0, 1, 1]
        offset = np.log([5., 6., 7., 6.])
        beta = np.array([.2, -.3])
        ll, score, hess = cp.conditional_terms(beta, y, x, groups, offset)
        eps = 1e-6
        numerical_score = np.empty(2)
        numerical_hess = np.empty((2, 2))
        for j in range(2):
            delta = np.eye(2)[j]*eps
            plus = cp.conditional_terms(beta+delta, y, x, groups, offset)
            minus = cp.conditional_terms(beta-delta, y, x, groups, offset)
            numerical_score[j] = (plus[0]-minus[0])/(2*eps)
            numerical_hess[:, j] = (plus[1]-minus[1])/(2*eps)
        np.testing.assert_allclose(score, numerical_score, atol=1e-8)
        np.testing.assert_allclose(hess, numerical_hess, atol=1e-8)
        np.testing.assert_allclose(hess, hess.T, atol=1e-12)

    def test_invalid_inputs_are_not_silently_imputed(self):
        with self.assertRaises(ValueError):
            cp.fit_conditional([1., np.nan], [[0.], [1.]], [0, 0], [0., 0.])
        with self.assertRaises(ValueError):
            cp.fit_conditional([1., .5], [[0.], [1.]], [0, 0], [0., 0.])
        with self.assertRaises(ValueError):
            cp.fit_conditional([1., 1.], [[0.], [1.]], [0, None], [0., 0.])

    def test_common_stratum_offset_cannot_change_conditional_likelihood(self):
        # A common log-rate shift is conditioned out, even if numerically large.
        ll, score, hess = cp.conditional_terms([0.], [1., 1.], [[0.], [1.]],
                                               [0, 0], [1e6, 1e6])
        self.assertAlmostEqual(ll, -2*np.log(2.), places=12)
        self.assertAlmostEqual(float(score[0]), 0., places=12)
        self.assertAlmostEqual(float(hess[0, 0]), -.5, places=12)


if __name__ == "__main__":
    unittest.main()
