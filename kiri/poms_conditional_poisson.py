"""Unpenalized conditional Poisson engine for the frozen PoMS design.

No raw observations or group identifiers are returned by ``fit_conditional``.
The caller owns scientific eligibility, covariate scaling, dependence and
whole-site/year sensitivity. No Wald tests or confidence intervals are made.
"""
import numpy as np
from scipy.optimize import linprog, minimize
from scipy.special import logsumexp

SCORE_TOL = 1e-8
AGREEMENT_ATOL = 1e-6
AGREEMENT_RTOL = 1e-6
SEPARATION_TOL = 1e-9
LP_FEASIBILITY_TOL = 1e-10
PROFILE_STEPS = (-1., -.5, -.25, 0., .25, .5, 1.)


def _missing_group(value):
    if value is None:
        return True
    if isinstance(value, tuple):
        return any(_missing_group(v) for v in value)
    if isinstance(value, (float, np.floating)):
        return not np.isfinite(value)
    return False


class _Likelihood:
    def __init__(self, y, x, offset, indices):
        self.y = y
        self.x = x
        self.offset = offset
        self.indices = indices
        self.p = x.shape[1]
        self.total = float(sum(y[ix].sum() for ix in indices))

    def terms(self, beta):
        beta = np.asarray(beta, dtype=float)
        if beta.shape != (self.p,) or not np.isfinite(beta).all():
            raise ValueError("coefficient vector must be finite and match the design")
        ll = 0.0
        score = np.zeros(self.p)
        info = np.zeros((self.p, self.p))
        for ix in self.indices:
            y = self.y[ix]
            x = self.x[ix]
            total = y.sum()
            eta = self.offset[ix] + x @ beta
            if not np.isfinite(eta).all():
                raise FloatingPointError("nonfinite conditional linear predictor")
            # The stratum intercept cancels. Subtract it before logsumexp
            # rather than subtracting two potentially large log likelihoods.
            eta = eta - np.max(eta)
            log_probability = eta - logsumexp(eta)
            probability = np.exp(log_probability)
            mean = probability @ x
            centered = x - mean
            ll += float(y @ log_probability)
            score += y @ x - total * mean
            info += total * (centered.T @ (probability[:, None] * centered))
        if not np.isfinite(ll) or not np.isfinite(score).all() or not np.isfinite(info).all():
            raise FloatingPointError("nonfinite conditional likelihood derivatives")
        return ll, score, -info


def _prepare(y, x, groups, offset):
    y = np.asarray(y, dtype=float)
    x = np.asarray(x, dtype=float)
    offset = np.asarray(offset, dtype=float)
    groups = list(groups)
    if y.ndim != 1 or x.ndim != 2 or x.shape[0] != len(y) or x.shape[1] < 1:
        raise ValueError("response/design dimensions invalid")
    if offset.shape != y.shape or len(groups) != len(y):
        raise ValueError("offset/group dimensions invalid")
    if not np.isfinite(y).all() or (y < 0).any() or not np.equal(y, np.floor(y)).all():
        raise ValueError("response must be observed nonnegative integer counts")
    if not np.isfinite(x).all() or not np.isfinite(offset).all():
        raise ValueError("design and offsets must be finite; no missing-value imputation")
    by_group = {}
    for i, group in enumerate(groups):
        if _missing_group(group):
            raise ValueError("missing group key")
        try:
            by_group.setdefault(group, []).append(i)
        except TypeError as exc:
            raise ValueError("group keys must be one-dimensional and hashable") from exc
    mask = np.zeros(len(y), dtype=bool)
    indices = []
    zero = singleton = constant_positive = 0
    for raw in by_group.values():
        ix = np.asarray(raw, dtype=int)
        total = y[ix].sum()
        if total == 0:
            zero += 1
        elif len(ix) == 1:
            singleton += 1
        else:
            indices.append(ix)
            mask[ix] = True
            constant_positive += int(np.all(y[ix] == y[ix][0]) and y[ix][0] > 0)
    model = _Likelihood(y, x, offset, indices)
    support = dict(input_rows=len(y), input_groups=len(by_group),
                   informative_rows=int(mask.sum()), informative_groups=len(indices),
                   zero_total_groups=zero, positive_singleton_groups=singleton,
                   constant_positive_groups_retained=constant_positive,
                   dropped_rows=int((~mask).sum()), positive_informative_rows=int((y[mask] > 0).sum()),
                   informative_total_count=float(y[mask].sum()), parameters=x.shape[1])
    return model, mask, support


def informative_mask(y, X, groups):
    """Private row bookkeeping: exclude only total-zero groups and singletons."""
    return _prepare(y, X, groups, np.zeros(len(y)))[1]


def conditional_terms(beta, y, X, groups, offset):
    """Return log likelihood, score and log-likelihood Hessian (constants omitted)."""
    model, _, _ = _prepare(y, X, groups, offset)
    return model.terms(beta)


def _design(model):
    difference = np.vstack([model.x[ix] - model.x[ix][0] for ix in model.indices])
    singular = np.linalg.svd(difference, compute_uv=False)
    tol = float(singular[0] * max(difference.shape) * np.finfo(float).eps) if len(singular) else 0.
    rank = int((singular > tol).sum())
    fog = difference[:, 0]
    residual = fog if model.p == 1 else fog - difference[:, 1:] @ np.linalg.lstsq(difference[:, 1:], fog, rcond=None)[0]
    return dict(rank=rank, parameters=model.p, rank_tolerance=tol,
                singular_values=singular.tolist(), fog_residual_sum_squares=float(residual @ residual))


def _information(info):
    if not np.isfinite(info).all():
        return dict(finite=False, positive_definite=False)
    info = (info + info.T) / 2
    eigen = np.linalg.eigvalsh(info)
    tol = float(max(abs(eigen)) * max(info.shape) * np.finfo(float).eps) if len(eigen) else 0.
    positive = bool(len(eigen) and eigen[0] > tol)
    marginal = float(info[0, 0])
    if len(info) == 1:
        schur = marginal
    else:
        schur = marginal - float(info[0, 1:] @ np.linalg.pinv(info[1:, 1:]) @ info[1:, 0])
    schur = max(0., schur)
    return dict(finite=True, positive_definite=positive, eigenvalues=eigen.tolist(),
                eigenvalue_tolerance=tol,
                condition_number=float(eigen[-1] / eigen[0]) if positive else None,
                fog_marginal_information=marginal, fog_schur_information=schur,
                fog_information_fraction=schur / marginal if marginal > 0 else None)


def _separation(model):
    differences = []
    for ix in model.indices:
        x = model.x[ix]
        for i in np.flatnonzero(model.y[ix] > 0):
            differences.append(x - x[i])
    a = np.vstack(differences)
    scale = np.max(np.abs(a), axis=1)
    a = a[scale > 0] / scale[scale > 0, None]
    if not len(a):
        return dict(status="no_separation", objective=0., constraints=0,
                    maximum_constraint=0., minimum_constraint=0.)
    result = linprog(a.sum(axis=0), A_ub=a, b_ub=np.zeros(len(a)),
                     bounds=[(-1., 1.)] * model.p, method="highs",
                     options=dict(primal_feasibility_tolerance=LP_FEASIBILITY_TOL,
                                  dual_feasibility_tolerance=LP_FEASIBILITY_TOL))
    report = dict(status="check_failed", solver_status=int(result.status), constraints=len(a),
                  contrast_scaling="each nonzero constraint divided by its positive maximum absolute entry",
                  tolerance=SEPARATION_TOL, solver_feasibility_tolerance=LP_FEASIBILITY_TOL,
                  certificate_maximum_positive_constraint=0.)
    if not result.success or result.x is None or not np.isfinite(result.x).all():
        return report
    values = a @ result.x
    objective = float(values.sum())
    report.update(objective=objective, maximum_constraint=float(values.max()), minimum_constraint=float(values.min()))
    # Solver feasibility tolerances (and removal of tiny matrix entries) are
    # not a mathematical recession certificate. Recheck the original scaled
    # constraints. Any positive residual is ambiguous and fails closed, even
    # when a solver would accept it as rounding error. Never convert that
    # ambiguity into a claim that no finite MLE exists.
    if values.max() > 0. or not np.isfinite(objective):
        report["reason"] = "positive_or_nonfinite_recession_constraint"
        return report
    separated = objective < -SEPARATION_TOL and values.min() < -SEPARATION_TOL
    report["status"] = "separated" if separated else "no_separation"
    return report


def _optimize(model, starts):
    fits = []
    report = []
    for start in starts:
        def objective(beta):
            ll, score, _ = model.terms(beta)
            return -ll, -score

        def hessian(beta):
            return -model.terms(beta)[2]

        try:
            result = minimize(objective, np.asarray(start, dtype=float), jac=True, hess=hessian,
                              method="trust-exact", options=dict(gtol=1e-9, maxiter=500))
            ll, score, negative_info = model.terms(result.x)
            scaled = float(np.max(np.abs(score)) / max(1., model.total))
            information = _information(-negative_info)
            verified = bool(np.isfinite(ll) and np.isfinite(result.x).all() and
                            scaled <= SCORE_TOL and information["positive_definite"])
            report.append(dict(reported_success=bool(result.success), iterations=int(result.nit),
                               scaled_score=scaled, verified=verified))
            fits.append((result.x, ll, information))
        except (ValueError, FloatingPointError, np.linalg.LinAlgError):
            report.append(dict(reported_success=False, verified=False, reason="numerical_failure"))
            fits.append(None)
    details = dict(method="trust-exact", start_checks=report, starts_agree=False,
                   maximum_scaled_score=max((r["scaled_score"] for r in report if "scaled_score" in r), default=None))
    if not all(r["verified"] for r in report):
        return None, details, "optimization_failed"
    first, second = fits
    agree = (np.allclose(first[0], second[0], atol=AGREEMENT_ATOL, rtol=AGREEMENT_RTOL) and
             abs(first[1] - second[1]) / max(1., model.total) <= 1e-9)
    details["starts_agree"] = bool(agree)
    if not agree:
        return None, details, "start_disagreement"
    return max(fits, key=lambda f: f[1]), details, None


def _rate_ratio(beta):
    if beta > np.log(np.finfo(float).max):
        return None, "overflow_log_scale_retained"
    if beta < np.log(np.nextafter(0., 1.)):
        return None, "underflow_log_scale_retained"
    return float(np.exp(beta)), "finite"


def _profile(model, beta, maximum):
    rows = []
    for step in PROFILE_STEPS:
        fixed = float(beta[0] + step)
        row = dict(fog_beta=fixed, displacement=float(step))
        if model.p == 1:
            ll = model.terms(np.array([fixed]))[0]
            row.update(status="finite_profile", loglike=float(ll), relative_loglike=float(ll - maximum))
        else:
            nuisance = _Likelihood(model.y, model.x[:, 1:], model.offset + fixed * model.x[:, 0], model.indices)
            result, check, failure = _optimize(nuisance, [beta[1:], beta[1:] + .1])
            if failure:
                row.update(status="profile_optimization_failed", optimization=check)
            else:
                row.update(status="finite_profile", loglike=float(result[1]),
                           relative_loglike=float(result[1] - maximum))
        rows.append(row)
    return rows


def fit_conditional(y, X, groups, offset, feature_names=None, profile=True):
    """Fit only after within-stratum rank and finite-MLE checks pass.

    First column is the prescaled fog term. Failure statuses never contain a
    substitute penalized estimate. ``profile`` is a fixed local likelihood
    grid, not a confidence interval. Group labels/indices are never returned.
    """
    model, _, support = _prepare(y, X, groups, offset)
    names = list(feature_names) if feature_names is not None else ["fog"] + ["control_" + str(i) for i in range(1, model.p)]
    if len(names) != model.p or not all(isinstance(x, str) and x for x in names) or len(set(names)) != len(names):
        raise ValueError("feature names must be nonblank, unique and match the design")
    report = dict(status="no_informative_groups", feature_names=names, support=support,
                  inference="working conditional mean; no Wald p-values or confidence intervals")
    if not model.indices:
        return report
    report["design"] = _design(model)
    report["null_information"] = _information(-model.terms(np.zeros(model.p))[2])
    if report["design"]["rank"] < model.p:
        report["status"] = "rank_deficient"
        return report
    report["separation"] = _separation(model)
    if report["separation"]["status"] == "check_failed":
        report["status"] = "separation_check_failed"
        return report
    if report["separation"]["status"] == "separated":
        report["status"] = "no_finite_mle"
        return report
    result, optimization, failure = _optimize(model, [np.zeros(model.p), np.full(model.p, .1)])
    report["optimization"] = optimization
    if failure:
        report["status"] = failure
        return report
    beta, ll, info = result
    rr, rr_status = _rate_ratio(float(beta[0]))
    report.update(status="finite_mle", coef=beta.tolist(), fog_beta=float(beta[0]),
                  rate_ratio_per_1pp=rr, rate_ratio_status=rr_status,
                  loglike=float(ll), information=info)
    if profile:
        report["profile"] = _profile(model, beta, ll)
        report["profile_note"] = "Fixed local likelihood grid; not a confidence interval or significance test."
    return report
