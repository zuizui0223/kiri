"""Frozen V0.46 eligibility, design and diagnostic sweeps.

Only aggregate reports are returned by ``analyze``. ``cohort`` and
``model_matrix`` are private-data helpers: never serialize their outputs.
No files are read/written and no acquisition or model selection occurs here.
"""
from collections import Counter

import numpy as np
import pandas as pd

from kiri import poms_conditional_poisson as cp

APIS = "Apis mellifera"
FEATURE_NAMES = ["fog_per_1pp", "season_linear", "season_quadratic", "temperature_per5C",
                 "mean_beaufort", "sunshine_per25pct", "log1p_flowering_labels"]
STRATUM = ["x1km_square", "_trap_label", "year"]
VISIT = ["x1km_square", "_local_day"]
EXPOSURE = ["station", "_local_day"]
FLAGS = ("model_wind_fractional", "model_wind_above5", "model_height_review",
         "model_habitat_unrecorded", "model_apis_higher_rank_ambiguity")


def _eligibility(attached):
    required = {"sample_id", "x1km_square", "station", "_local_day", "year", "_trap_label",
                "_temporal_visit_ok", "effort_ok", "hours", "model_taxonomy_ok",
                "model_flower_complete", "model_control_valid", "fog_supported", "fog_rate",
                "mean_temperature", "mean_wind", "numeric_sun", "model_flower_taxa",
                "model_moved_state", "numeric_moved", APIS, *FLAGS}
    if not required <= set(attached):
        raise ValueError("attached modeling input columns missing")
    d = attached.copy()
    if d.sample_id.isna().any() or d.sample_id.duplicated().any():
        raise ValueError("attached sample keys must be unique and nonmissing")
    dates = pd.to_datetime(d["_local_day"], errors="coerce")
    year = pd.to_numeric(d.year, errors="coerce")
    nominal = pd.to_numeric(d["_trap_label"], errors="coerce")
    hours = pd.to_numeric(d.hours, errors="coerce")
    y = pd.to_numeric(d[APIS], errors="coerce")
    fog = pd.to_numeric(d.fog_rate, errors="coerce")
    flowers = pd.to_numeric(d.model_flower_taxa, errors="coerce")
    controls = d[["mean_temperature", "mean_wind", "numeric_sun"]].apply(pd.to_numeric, errors="coerce")
    keys = d[["x1km_square", "station"]].notna().all(axis=1)
    for field in ("x1km_square", "station"):
        keys &= d[field].astype("string").str.strip().ne("").fillna(False)
    checks = dict(
        valid_source_visit=d["_temporal_visit_ok"].eq(True),
        valid_keys=keys,
        valid_local_date=dates.notna() & np.isfinite(year) & dates.dt.year.eq(year),
        nominal_trap=nominal.isin([1, 2, 3, 4, 5]),
        undisturbed_effort=d.effort_ok.eq(True) & np.isfinite(hours) & hours.between(5, 7),
        taxonomy=d.model_taxonomy_ok.eq(True) & ~d.model_apis_higher_rank_ambiguity.eq(True),
        observed_count=np.isfinite(y) & y.ge(0) & y.eq(np.floor(y)),
        flowers=d.model_flower_complete.eq(True) & np.isfinite(flowers) & flowers.ge(1) & flowers.eq(np.floor(flowers)),
        controls=d.model_control_valid.eq(True) & np.isfinite(controls).all(axis=1)
                 & controls.mean_wind.between(0, 12) & controls.numeric_sun.between(0, 100),
        supported_weather=d.fog_supported.eq(True) & np.isfinite(fog) & fog.between(0, 1),
    )
    keep = pd.DataFrame(checks, index=d.index).fillna(False).all(axis=1)
    d["_model_doy"] = dates.dt.dayofyear
    d["year"] = year
    d["_trap_label"] = nominal
    d["hours"] = hours
    d[APIS] = y
    d["fog_rate"] = fog
    d["model_flower_taxa"] = flowers
    d[controls.columns] = controls
    audit = dict(source_samples=len(d), eligible_samples=int(keep.sum()),
                 excluded_samples=int((~keep).sum()),
                 failed_gate_counts={name: int((~valid.fillna(False)).sum()) for name, valid in checks.items()},
                 gate_counts_are_overlapping=True,
                 source_flags={flag: int(d[flag].eq(True).sum()) for flag in FLAGS},
                 source_movement_states={str(k): int(v) for k, v in d.model_moved_state.fillna("unknown").value_counts().items()})
    result = d.loc[keep].copy()
    if result.duplicated(VISIT + ["_trap_label"]).any():
        raise ValueError("duplicate eligible nominal trap contradicts source visit validity")
    return result, audit


def cohort(attached):
    """Private eligible sample rows; historical flower/control flags are unused."""
    return _eligibility(attached)[0]


def model_matrix(rows):
    """Private unaggregated sample design; no intercept or empirical rescaling."""
    d = (rows["_model_doy"].to_numpy(dtype=float) - 200.) / 30.
    x = np.column_stack([100. * rows.fog_rate.to_numpy(dtype=float), d, d*d,
                         (rows.mean_temperature.to_numpy(dtype=float) - 20.) / 5.,
                         rows.mean_wind.to_numpy(dtype=float), rows.numeric_sun.to_numpy(dtype=float) / 25.,
                         np.log1p(rows.model_flower_taxa.to_numpy(dtype=float))])
    groups = [(square, int(trap), int(year)) for square, trap, year in
              rows[STRATUM].itertuples(index=False, name=None)]
    return dict(y=rows[APIS].to_numpy(dtype=float), X=x, groups=groups,
                offset=np.log(rows.hours.to_numpy(dtype=float)), feature_names=list(FEATURE_NAMES))


def _number(d, columns):
    return len(d[columns].drop_duplicates())


def _support(d):
    positive = d.loc[d[APIS].gt(0)]
    strata = d.groupby(STRATUM, dropna=False).agg(samples=("sample_id", "size"),
                 visits=("_local_day", "nunique"), total=(APIS, "sum"), fog_levels=("fog_rate", "nunique"))
    visit_traps = d.groupby(VISIT, dropna=False)["_trap_label"].nunique()
    movement = d.model_moved_state.fillna("unknown").value_counts()
    return dict(samples=len(d), monad_date_visits=_number(d, VISIT),
                station_date_units=_number(d, EXPOSURE), monads=int(d.x1km_square.nunique()),
                stations=int(d.station.nunique()), years=int(d.year.nunique()),
                strata=len(strata), site_years=_number(d, ["x1km_square", "year"]),
                positive_samples=len(positive), positive_visits=_number(positive, VISIT),
                positive_monads=int(positive.x1km_square.nunique()),
                positive_stations=int(positive.station.nunique()), total_catches=int(d[APIS].sum()),
                positive_strata=int(strata.total.gt(0).sum()),
                repeated_strata=int(strata.visits.ge(2).sum()),
                strata_with_varying_fog=int(strata.fog_levels.gt(1).sum()),
                positive_repeated_strata_with_varying_fog=int((strata.total.gt(0) & strata.visits.ge(2) & strata.fog_levels.gt(1)).sum()),
                all_five_trap_visits=int(visit_traps.eq(5).sum()),
                retained_traps_per_visit={str(int(k)): int(v) for k, v in visit_traps.value_counts().sort_index().items()},
                station_hours=float(d.hours.sum()),
                minimum_sample_hours=float(d.hours.min()) if len(d) else None,
                maximum_sample_hours=float(d.hours.max()) if len(d) else None,
                flags={flag: int(d[flag].eq(True).sum()) for flag in FLAGS},
                movement_states={str(k): int(v) for k, v in movement.items()})


def _design_audit(matrix, informative):
    x = matrix["X"]
    groups = {}
    for i, group in enumerate(matrix["groups"]):
        if informative[i]:
            groups.setdefault(group, []).append(i)
    if not groups:
        return dict(rank=0, parameters=len(FEATURE_NAMES), rank_tolerance=0.,
                    singular_values=[], fog_residual_sum_squares=0.)
    difference = np.vstack([x[ix] - x[ix[0]] for ix in groups.values()])
    singular = np.linalg.svd(difference, compute_uv=False)
    tol = float(singular[0] * max(difference.shape) * np.finfo(float).eps)
    fog = difference[:, 0]
    residual = fog - difference[:, 1:] @ np.linalg.lstsq(difference[:, 1:], fog, rcond=None)[0]
    return dict(rank=int((singular > tol).sum()), parameters=len(FEATURE_NAMES),
                rank_tolerance=tol, singular_values=singular.tolist(),
                fog_residual_sum_squares=float(residual @ residual))


def _analysis(rows, fit, profile=False):
    matrix = model_matrix(rows)
    informative = cp.informative_mask(matrix["y"], matrix["X"], matrix["groups"])
    result = dict(eligible=_support(rows), informative=_support(rows.loc[informative]),
                  design=_design_audit(matrix, informative))
    result["fit"] = cp.fit_conditional(**matrix, profile=profile) if fit else dict(status="audit_only")
    return result


def _summary(results, fit):
    statuses = Counter(r["fit"]["status"] for r in results)
    finite = [r["fit"]["fog_beta"] for r in results if r["fit"]["status"] == "finite_mle"]
    failures = len(results) - len(finite) if fit else 0
    return dict(assessed_specifications=len(results), attempted_models=len(results) if fit else 0,
                status_counts=dict(sorted(statuses.items())), finite_models=len(finite), failed_models=failures,
                all_models_finite=bool(fit and results and not failures),
                finite_beta_range=[float(min(finite)), float(max(finite))] if finite else None,
                finite_sign_counts=dict(negative=int(sum(v < 0 for v in finite)),
                                        zero=int(sum(v == 0 for v in finite)),
                                        positive=int(sum(v > 0 for v in finite))),
                stability_percentage=None,
                note="All failed specifications remain included; no stability proportion is calculated.")


def _cluster_fold(report, label):
    # Counts in a leave-one-cluster-out report can be subtracted from main
    # totals to reconstruct a species-by-site table. Publish only model and
    # numerical diagnostics; neither support counts nor likelihood totals.
    keep = {"status", "feature_names", "inference", "design", "null_information",
            "optimization", "coef", "fog_beta", "rate_ratio_per_1pp",
            "rate_ratio_status", "information", "reason"}
    fitted = {key: value for key, value in report["fit"].items() if key in keep}
    if "separation" in report["fit"]:
        allowed = {"status", "solver_status", "contrast_scaling", "tolerance",
                   "solver_feasibility_tolerance", "certificate_maximum_positive_constraint",
                   "objective", "maximum_constraint", "minimum_constraint"}
        fitted["separation"] = {key: value for key, value in report["fit"]["separation"].items() if key in allowed}
    return dict(label=label, design=report["design"], fit=fitted)


def _folds(rows, column, prefix, fit):
    folds = []
    # Keys are used privately and never returned, including in diagnostic errors.
    for number, value in enumerate(sorted(rows[column].unique(), key=str), 1):
        part = rows.loc[~rows[column].eq(value)].copy()
        report = _analysis(part, fit=fit, profile=False)
        if column == "year":
            report["label"] = f"year_{int(value)}"
            report["omitted_calendar_year"] = int(value)
        else:
            report = _cluster_fold(report, f"{prefix}_{number:02d}")
        folds.append(report)
    summary = _summary(folds, fit)
    summary["folds"] = len(folds)
    return dict(status="completed" if fit else "audit_only", folds=folds, summary=summary)


def analyze(attached_panels, fit=True):
    """Run the frozen primary/restriction/deletion analyses, publishing aggregates.

    ``fit=False`` performs eligibility, likelihood-informative row accounting
    and within-stratum design rank only. It never calls the likelihood fitter.
    The primary is always 10 km even if a restriction yields a different status.
    """
    if set(attached_panels) != {5, 10}:
        raise ValueError("both frozen radii, five and ten kilometres, are required")
    main, main_audit = _eligibility(attached_panels[10])
    restricted, restricted_audit = _eligibility(attached_panels[5])
    n_traps = main.groupby(VISIT, dropna=False)["_trap_label"].transform("nunique")
    complete = main.loc[n_traps.eq(5)].copy()
    not_moved = main.loc[main.model_moved_state.eq("not_moved") & main.numeric_moved.eq(0)].copy()
    analyses = dict(primary_10km=_analysis(main, fit, profile=True),
                    restriction_5km=_analysis(restricted, fit, profile=False),
                    complete_five_10km=_analysis(complete, fit, profile=False),
                    known_not_moved_10km=_analysis(not_moved, fit, profile=False))
    mapping = main[["x1km_square", "station"]].drop_duplicates()
    one_to_one = bool(mapping.groupby("x1km_square").station.nunique().le(1).all() and
                      mapping.groupby("station").x1km_square.nunique().le(1).all()) if len(mapping) else None
    clusters = dict(monads=int(mapping.x1km_square.nunique()), stations=int(mapping.station.nunique()),
                    mapping_links=len(mapping), one_to_one=one_to_one,
                    extra_station_deletions_required=bool(len(mapping) and not one_to_one))
    sweeps = dict(leave_square_out=_folds(main, "x1km_square", "square", fit),
                  leave_year_out=_folds(main, "year", "year", fit))
    if clusters["extra_station_deletions_required"]:
        sweeps["leave_station_out"] = _folds(main, "station", "station", fit)
    else:
        summary = _summary([], fit)
        summary["folds"] = 0
        sweeps["leave_station_out"] = dict(status="not_required_one_to_one" if one_to_one else "no_eligible_clusters",
                                           folds=[], summary=summary)
    all_results = list(analyses.values()) + [fold for sweep in sweeps.values() for fold in sweep["folds"]]
    primary = analyses["primary_10km"]["fit"]["status"]
    status = "audit_only" if not fit else "primary_finite" if primary == "finite_mle" else "primary_not_estimable"
    return dict(status=status, primary_fit_status=primary, species=APIS,
                feature_names=list(FEATURE_NAMES), conditioning="survey square x nominal pan-trap station x year",
                inputs={"5": restricted_audit, "10": main_audit}, analyses=analyses,
                cluster_mapping=clusters, sweeps=sweeps, sweep_summary=_summary(all_results, fit),
                interpretation="Exploratory exact-recorded-label catch association. Trap samples and same-data restrictions are not independent spatial validation. No causal, occupancy, abundance or adaptation claim; no Wald p-values or confidence intervals.")
