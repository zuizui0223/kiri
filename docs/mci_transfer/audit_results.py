"""Read-only reconstruction of the frozen MCI transfer evaluation.

This script never fits a model, alters a label, filters the saved evaluation,
or selects a model from the held-out results. It verifies saved artifacts and
writes separate audit tables. Calendar bounds use the upstream full 3-hour
schedule, including absent reports, rather than only the sampled feature rows.

Full audit:
    python docs/mci_transfer/audit_results.py --panel panel.csv.gz \
        --transfer results/transfer --coverage observations/coverage.csv \
        --observations observations/observations.csv --out results/audit

The optional --coverage-only mode audits the actual upstream inventory while
the independent feature extraction and model jobs are still running.
"""
from __future__ import annotations

import argparse
import calendar
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


MODELS = ("raw_cf", "train_prevalence", "logistic_height", "logistic_thermo", "hgb_thermo")
THERMAL = ("temperature_k", "relative_humidity_water", "saturation_deficit_water_pa",
           "cloud_liquid_kg_kg", "cloud_ice_kg_kg", "omega_pa_s")


def require(condition, message):
    if not bool(condition):
        raise ValueError(message)


def digest(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024*1024), b""):
            result.update(block)
    return result.hexdigest()


def keys_hash(frame):
    keys = sorted(f"{r.station_id}|{r.slot.isoformat()}" for r in frame.itertuples())
    return hashlib.sha256("\n".join(keys).encode()).hexdigest()


def boolean(series):
    value = series.astype("string").str.lower().str.strip()
    result = value.map({"true": True, "false": False, "1": True, "0": False,
                        "1.0": True, "0.0": False})
    require(not (series.notna() & result.isna()).any(), f"invalid boolean in {series.name}")
    return result.fillna(False).astype(bool)


def load_csv(path):
    return pd.read_csv(path, dtype={"station_id": str, "region": str}, low_memory=False)


def safe(value):
    if isinstance(value, dict):
        return {str(k): safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [safe(v) for v in value]
    if isinstance(value, (np.integer, np.floating, np.bool_)):
        value = value.item()
    return None if isinstance(value, float) and not np.isfinite(value) else value


def solar_day(slots, longitude, latitude):
    """Declared MCI solar sign rule, reproduced without importing fit code."""
    hour = slots.dt.hour.to_numpy()+slots.dt.minute.to_numpy()/60
    g = 2*np.pi/365*(slots.dt.day_of_year.to_numpy()-1+(hour-12)/24)
    eq = 229.18*(.000075+.001868*np.cos(g)-.032077*np.sin(g)-.014615*np.cos(2*g)-.040849*np.sin(2*g))
    dec = (.006918-.399912*np.cos(g)+.070257*np.sin(g)-.006758*np.cos(2*g)+.000907*np.sin(2*g)
           -.002697*np.cos(3*g)+.00148*np.sin(3*g))
    ha = np.deg2rad((hour*60+eq+4*np.asarray(longitude))/4-180)
    phi = np.deg2rad(np.asarray(latitude))
    return np.sin(phi)*np.sin(dec)+np.cos(phi)*np.cos(dec)*np.cos(ha) > 0


def daylight_basis_audit(obs, stations_path, coverage):
    stations = load_csv(stations_path).rename(columns={"latitude": "history_latitude", "longitude": "history_longitude"})
    merged = obs.merge(stations[["station_id", "history_latitude", "history_longitude"]],
                       on="station_id", how="left", validate="many_to_one")
    require(np.isfinite(merged[["history_latitude", "history_longitude"]]).all().all(), "missing frozen daylight coordinates")
    reported_day = solar_day(merged.slot, merged.longitude, merged.latitude)
    history_day = solar_day(merged.slot, merged.history_longitude, merged.history_latitude)
    require(np.array_equal(boolean(merged.is_day).to_numpy(), reported_day), "observation nominal daylight differs from reported-coordinate rule")
    different = reported_day != history_day
    mismatch = merged.assign(_mismatch=different, _known_mismatch=different & merged.y.notna(),
                              _positive_mismatch=different & merged.y.eq(1)).groupby(["region", "station_id", "year"]).agg(
        observed_rows=("slot", "size"), mismatched_rows=("_mismatch", "sum"),
        mismatched_known=("_known_mismatch", "sum"), mismatched_positive=("_positive_mismatch", "sum")).reset_index()
    # Check the actual calendar-bin numerators in the same frozen-history
    # coordinate basis as the upstream expected-slot denominator.
    bins = merged.assign(month=merged.slot.dt.month, diel=np.where(history_day, "day", "night"),
        known=merged.y.notna().astype(int), positive=merged.y.eq(1).astype(int),
        negative=merged.y.eq(0).astype(int), unknown=merged.y.isna().astype(int)).groupby(
            ["station_id", "year", "month", "diel"]).agg(observed_slots=("slot", "size"),
                labelled_slots=("known", "sum"), positive_slots=("positive", "sum"),
                negative_slots=("negative", "sum"), unknown_slots=("unknown", "sum"))
    target = coverage.set_index(["station_id", "year", "month", "diel"])[list(bins.columns)]
    require(np.array_equal(bins.reindex(target.index).fillna(0).to_numpy(), target.to_numpy()),
            "calendar diel-bin numerators differ from frozen-history coordinate basis")
    return {"coverage_basis": "Frozen station-history coordinates for numerator and expected calendar denominator",
        "model_feature_basis": "Reported station coordinates at the nominal slot",
        "same_basis_for_all_diel_annual_counts": True, "nominal_reported_daylight_rule_verified": True,
        "history_basis_calendar_numerators_verified": True,
        "observed_rows_with_different_daylight": int(different.sum()),
        "known_rows_with_different_daylight": int((different & merged.y.notna()).sum()),
        "positive_rows_with_different_daylight": int((different & merged.y.eq(1)).sum()),
        "station_years_with_differences": mismatch.loc[mismatch.mismatched_rows.gt(0)].to_dict(orient="records"),
        "interpretation": "Coordinate differences can reassign a small number of boundary reports between day and night; all-diel annual counts are unchanged. No labels or model predictions are changed."}


def calendar_audit(coverage_path, observations_path=None):
    coverage = load_csv(coverage_path)
    keys = ["station_id", "year", "month", "diel"]
    require(not coverage.duplicated(keys).any(), "duplicate upstream calendar strata")
    counts = ("expected_slots", "observed_slots", "labelled_slots", "positive_slots",
              "negative_slots", "unknown_slots", "no_observation_slots")
    require((coverage[list(counts)] >= 0).all().all(), "negative upstream coverage counts")
    require((coverage.observed_slots == coverage.labelled_slots+coverage.unknown_slots).all(),
            "observed calendar counts do not equal known+unknown")
    require((coverage.labelled_slots == coverage.positive_slots+coverage.negative_slots).all(),
            "known calendar counts do not equal positive+negative")
    require((coverage.expected_slots == coverage.observed_slots+coverage.no_observation_slots).all(),
            "calendar denominator excludes absent observations")
    require(np.allclose(coverage.fog_frequency_lower_bound, coverage.positive_slots/coverage.expected_slots),
            "upstream lower bounds do not use the full schedule")
    require(np.allclose(coverage.fog_frequency_upper_bound, 1-coverage.negative_slots/coverage.expected_slots),
            "upstream upper bounds do not use the full schedule")
    sy = coverage.groupby(["station_id", "year"]).expected_slots.sum()
    require(len(sy) == coverage.station_id.nunique()*coverage.year.nunique(),
            "coverage omits an entire frozen station-year")
    expected = np.array([(366 if calendar.isleap(int(year)) else 365)*8 for _, year in sy.index])
    require(np.array_equal(sy.to_numpy(), expected), "station-year expected slots differ from a full 3-hour calendar")
    daylight_audit = {"coverage_basis": "Frozen station-history coordinates", "model_feature_basis": "Reported coordinates at nominal slots",
                      "boundary_mismatches": "not evaluated without observations and selected_stations.csv"}
    if observations_path:
        obs = load_csv(observations_path)
        obs["slot"] = pd.to_datetime(obs.slot, utc=True, format="mixed")
        require(not obs.duplicated(["station_id", "slot"]).any(), "duplicate upstream station slots")
        obs["year"] = obs.slot.dt.year
        observed = obs.assign(known=obs.y.notna().astype(int), positive=obs.y.eq(1).astype(int),
                              negative=obs.y.eq(0).astype(int), unknown=obs.y.isna().astype(int)).groupby(
            ["station_id", "year"]).agg(observed_slots=("slot", "size"), labelled_slots=("known", "sum"),
                positive_slots=("positive", "sum"), negative_slots=("negative", "sum"), unknown_slots=("unknown", "sum"))
        expected_counts = coverage.groupby(["station_id", "year"])[list(observed.columns)].sum()
        require(set(observed.index) <= set(expected_counts.index), "observations include unplanned station-years")
        joined = observed.reindex(expected_counts.index).fillna(0).astype(int)
        require(np.array_equal(joined.to_numpy(), expected_counts.to_numpy()),
                "upstream observations do not reproduce full-calendar coverage counts")
        stations_path = Path(observations_path).parent/"selected_stations.csv"
        if stations_path.exists():
            daylight_audit = daylight_basis_audit(obs, stations_path, coverage)
    rows = []
    scopes = [("all_frozen_station_years", coverage)]
    if "metadata_period_overlap" in coverage:
        scopes.append(("metadata_period_overlap_only", coverage.loc[boolean(coverage.metadata_period_overlap)]))
    for scope, frame in scopes:
        groups = [(region, year, part) for (region, year), part in frame.groupby(["region", "year"])]
        groups += [(region, "all", part) for region, part in frame.groupby("region")]
        groups += [("ALL", year, part) for year, part in frame.groupby("year")]
        groups.append(("ALL", "all", frame))
        for region, year, part in groups:
            row = {"scope": scope, "region": region, "year": year,
                   "n_stations": int(part.station_id.nunique()),
                   **{name: int(part[name].sum()) for name in counts}}
            n, known = row["expected_slots"], row["labelled_slots"]
            row.update(observation_fraction=row["observed_slots"]/n,
                known_label_fraction=row["labelled_slots"]/n,
                known_label_positive_fraction=row["positive_slots"]/known if known else np.nan,
                full_calendar_lower_bound=row["positive_slots"]/n,
                full_calendar_upper_bound=1-row["negative_slots"]/n,
                unresolved_calendar_slots=row["unknown_slots"]+row["no_observation_slots"])
            rows.append(row)
    summary = {"status": "verified_full_calendar_counts", "n_frozen_stations": int(coverage.station_id.nunique()),
               "years": sorted(int(v) for v in coverage.year.unique()),
               "n_station_years": len(sy), **{name: int(coverage[name].sum()) for name in counts},
               "bounds_scope": "Fog-label proxy worst-case bounds across the full fixed 3-hour calendar, not confidence intervals or estimated cloud immersion.",
               "observation_rows_reconstructed": observations_path is not None,
               "diel_coordinate_basis_audit": daylight_audit,
               "coverage_sha256": digest(coverage_path)}
    return pd.DataFrame(rows), summary


def independent_support(panel):
    finite = np.isfinite(panel[["raw_cf", "height_above_model_m", "elevation_m", "latitude", "longitude"] + list(THERMAL)]).all(axis=1)
    return (finite & panel.raw_cf.between(0, 1) & panel.latitude.between(-90, 90) &
        panel.longitude.between(-180, 180) & panel.temperature_k.between(100, 400) &
        panel.relative_humidity_water.ge(0) & panel.cloud_liquid_kg_kg.ge(0) & panel.cloud_ice_kg_kg.ge(0) &
        boolean(panel.thermodynamic_supported) & panel.thermodynamic_below_ground_weight.eq(0) &
        panel.time.notna() & panel.slot.notna() & panel.station_id.notna() & panel.region.notna())


def verify_scores(root, predictions, protocol, summary):
    """Recompute proper scores and the paired region weighting from saved rows."""
    details = pd.read_csv(root/"region_metrics.csv", dtype={"period": str})
    pairs = pd.read_csv(root/"pairwise_region_metrics.csv", dtype={"period": str})
    aggregate = pd.read_csv(root/"region_balanced_metrics.csv", dtype={"period": str})
    contrasts = pd.read_csv(root/"pairwise_region_balanced_metrics.csv", dtype={"period": str})
    require(not details.duplicated(["view", "region", "period", "model"]).any(), "duplicate regional metric rows")
    require(not pairs.duplicated(["view", "region", "period", "model_a", "model_b"]).any(), "duplicate paired-region metric rows")
    grouped = {key: frame for key, frame in predictions.groupby(["view", "region"])}
    clip = protocol["probability_clip"]
    def subset(view, region, period):
        part = grouped[(view, region)]
        return part if period == "all" else part.loc[part.year.eq(int(period))]
    def scores(part, name):
        p, y = part["p_"+name].to_numpy(float), part.y.to_numpy(float)
        q = np.clip(p, clip, 1-clip)
        bins = part.groupby(["station_id", "month", "diel"])[["y", "p_"+name]].mean()
        return {"brier": float(np.mean((p-y)**2)),
                "log_loss": float(np.mean(-y*np.log(q)-(1-y)*np.log(1-q))),
                "observed_frequency": float(y.mean()), "predicted_frequency": float(p.mean()),
                "bias": float((p-y).mean()),
                "station_month_diel_mae": float((bins["p_"+name]-bins.y).abs().mean())}
    audits = []
    for record in details.itertuples():
        part = subset(record.view, record.region, record.period)
        scored = part.dropna(subset=["y", "p_"+record.model])
        require(record.n_input == len(part) and record.n_known == int(part.y.notna().sum()) and record.n_scored == len(scored),
                "regional score denominator mismatch")
        require(record.n_positive == int(scored.y.sum()), "regional score outcome count mismatch")
        recalculated = scores(scored, record.model)
        for name, value in recalculated.items():
            require(np.isclose(getattr(record, name), value, atol=1e-12, rtol=1e-12), f"regional {name} mismatch")
        audits.append({"view": record.view, "region": record.region, "period": record.period,
                       "model": record.model, "n_scored": len(scored), **recalculated, "verified": True})
    for record in pairs.itertuples():
        part = subset(record.view, record.region, record.period).dropna(subset=["y", "p_"+record.model_a, "p_"+record.model_b])
        require(record.n_matched == len(part), "paired score denominator mismatch")
        a, b = scores(part, record.model_a), scores(part, record.model_b)
        for name in ("brier", "log_loss", "station_month_diel_mae"):
            require(np.isclose(getattr(record, name+"_a"), a[name], atol=1e-12, rtol=1e-12) and
                    np.isclose(getattr(record, name+"_b"), b[name], atol=1e-12, rtol=1e-12) and
                    np.isclose(getattr(record, name+"_b_minus_a"), b[name]-a[name], atol=1e-12, rtol=1e-12),
                    f"paired {name} differs from identical-row comparison")
    for record in aggregate.itertuples():
        part = details.loc[details.view.eq(record.view) & details.period.eq(record.period) & details.model.eq(record.model)]
        require(record.n_regions == len(part) and record.n_scored == int(part.n_scored.sum()), "aggregate model denominator mismatch")
        require(record.n_roc_auc_regions == int(part.roc_auc.notna().sum()) and
                record.n_pr_auc_regions == int(part.pr_auc.notna().sum()), "AUC region denominator mismatch")
        for name in ("brier", "log_loss", "roc_auc", "pr_auc", "station_month_diel_mae"):
            require(np.isclose(getattr(record, name), part[name].mean(), equal_nan=True, atol=1e-12, rtol=1e-12),
                    "model summary does not weight regions equally")
    rng = np.random.default_rng(protocol["random_state"])
    replicates = summary["config"]["bootstrap_replicates"]
    for key, group in pairs.groupby(["view", "period", "model_a", "model_b"]):
        view, period, a, b = key
        rows = contrasts.loc[contrasts.view.eq(view) & contrasts.period.eq(period) & contrasts.model_a.eq(a) & contrasts.model_b.eq(b)]
        require(len(rows) == 1, "missing or duplicate aggregate contrast")
        record = rows.iloc[0]
        require(record.n_regions == len(group) and record.n_matched == int(group.n_matched.sum()), "paired aggregate denominator mismatch")
        require(record.n_regions_brier_improved == int(group.brier_b_minus_a.lt(0).sum()), "regional improvement count mismatch")
        for name in ("brier_b_minus_a", "log_loss_b_minus_a", "roc_auc_b_minus_a", "pr_auc_b_minus_a", "station_month_diel_mae_b_minus_a"):
            require(np.isclose(record[name], group[name].mean(), equal_nan=True, atol=1e-12, rtol=1e-12),
                    "paired summary uses different regional weighting")
        limits = [np.nan, np.nan]
        if len(group) >= 3:
            draws = rng.choice(group.brier_b_minus_a.to_numpy(float), size=(replicates, len(group)), replace=True).mean(axis=1)
            limits = np.quantile(draws, [.025, .975])
        actual = record[["brier_difference_region_bootstrap_lower", "brier_difference_region_bootstrap_upper"]].to_numpy(float)
        require(np.allclose(actual, limits, equal_nan=True, atol=1e-12, rtol=1e-12),
                "uncertainty is not the declared whole-region bootstrap")
    return pd.DataFrame(audits), {"region_model_scores": len(details), "paired_region_scores": len(pairs),
                                  "region_mean_model_scores": len(aggregate), "region_bootstrap_contrasts": len(contrasts)}


def full_audit(panel_path, transfer_dir, coverage_path, observations_path=None):
    root = Path(transfer_dir)
    summary = json.loads((root/"summary.json").read_text())
    protocol = json.loads((root/"protocol.json").read_text())
    development = set(protocol["development_years"])
    validation = set(protocol["validation_years"])
    require(not development & validation, "development and validation year overlap")
    require(digest(root/"protocol.json") == summary["protocol_sha256"], "protocol hash mismatch")
    require(digest(panel_path) == summary["input_sha256"], "model input hash mismatch")
    require(summary["release_ready"] is False and summary["final_refit"] is False, "unvalidated release/refit flag")
    panel = load_csv(panel_path).reset_index(drop=True)
    panel["row_id"] = np.arange(len(panel))
    for name in ("time", "slot"):
        panel[name] = pd.to_datetime(panel[name], utc=True, format="mixed")
    require(not panel.duplicated(["station_id", "slot"]).any(), "duplicate input station slots")
    require((panel.y.isna() | panel.y.isin([0, 1])).all(), "input includes invalid labels")
    require(panel.groupby("station_id").region.nunique().le(1).all(), "station crosses regional folds")
    panel["year"] = panel.slot.dt.year
    require(set(panel.year.unique()) == development | validation, "unexpected or absent input year")
    # Exact daylight context is supplied by feature extraction; all finite 0/1
    # values are equivalent to the model's string-normalized day indicator.
    panel["is_day"] = boolean(panel.is_day)
    common = independent_support(panel)
    panel["common_supported_audit"] = common
    train_pool = panel.loc[panel.year.isin(development) & common & panel.y.notna()]
    predictions = load_csv(root/"predictions.csv.gz")
    predictions["slot"] = pd.to_datetime(predictions.slot, utc=True, format="mixed")
    require(np.array_equal(predictions.year.to_numpy(), predictions.slot.dt.year.to_numpy()), "prediction year differs from nominal slot")
    require(predictions.row_id.isin(panel.index).all(), "prediction refers to an unknown input row")
    original = panel.loc[predictions.row_id]
    for name in ("station_id", "region", "slot"):
        require(np.array_equal(predictions[name].to_numpy(), original[name].to_numpy()), f"prediction {name} differs from its input row")
    require(np.allclose(predictions.y, original.y, equal_nan=True), "a prediction view contains altered labels")
    require(np.array_equal(boolean(predictions.common_supported).to_numpy(), common.loc[predictions.row_id].to_numpy()),
            "a prediction view has a different input-support mask")
    for model in MODELS:
        values = predictions["p_"+model]
        require((values.isna() | (np.isfinite(values) & values.between(0, 1))).all(), "invalid saved probability")
    require(not predictions.duplicated(["view", "station_id", "slot"]).any(), "duplicate prediction view/station/slot")
    require(set(predictions.view) <= {"development_region", "region_temporal", "known_station_temporal"}, "unknown prediction view")
    canonical = predictions.loc[predictions.view.ne("known_station_temporal")].set_index("row_id").sort_index()
    require(np.array_equal(canonical.index.to_numpy(), panel.index.to_numpy()), "primary/development predictions do not cover each input row once")
    require(np.array_equal(canonical.station_id.to_numpy(), panel.station_id.to_numpy()), "prediction row identity drift")
    require(np.array_equal(canonical.slot.to_numpy(), panel.slot.to_numpy()), "prediction nominal-time drift")
    require(np.allclose(canonical.y, panel.y, equal_nan=True), "saved labels differ from input")
    require(np.array_equal(boolean(canonical.common_supported).to_numpy(), common.to_numpy()), "common support differs from independent reconstruction")
    require(set(predictions.loc[predictions.view.eq("development_region"), "year"]) <= development, "validation year in development view")
    require(set(predictions.loc[predictions.view.ne("development_region"), "year"]) <= validation, "development year in held-out view")
    fits = pd.read_csv(root/"fits.csv")
    require(not fits.fold_id.duplicated().any(), "duplicate fit records")
    require(set(predictions.fold_id) <= set(fits.fold_id), "predictions refer to an unrecorded fit")
    fit_tables, train_by_fold = [], {}
    for fit in fits.itertuples():
        region = None if fit.fold_id == "all_development_regions" else fit.fold_id.removeprefix("outside_")
        train = train_pool if region is None else train_pool.loc[train_pool.region.ne(region)]
        require(fit.training_keys_sha256 == keys_hash(train), f"outer training hash mismatch: {fit.fold_id}")
        require(fit.n_train == len(train) and fit.n_train_common == len(train), f"outer training row count mismatch: {fit.fold_id}")
        require(fit.n_train_positive == int(train.y.sum()), f"outer training outcome count mismatch: {fit.fold_id}")
        require(json.loads(fit.training_years_json) == sorted(train.year.unique().tolist()), "outer training years mismatch")
        require(json.loads(fit.training_regions_json) == sorted(train.region.unique().tolist()), "outer training regions mismatch")
        train_by_fold[fit.fold_id] = train
        part = predictions.loc[predictions.fold_id.eq(fit.fold_id)]
        available = boolean(part.common_supported)
        require(np.array_equal(boolean(part.station_seen_in_training).to_numpy(), part.station_id.isin(set(train.station_id)).to_numpy()), "seen-station audit differs from training identities")
        if region is not None:
            require(part.region.eq(region).all(), "outer-region predictions assigned to another region")
            require(not boolean(part.station_seen_in_training).any(), "regional fold includes a training station")
        else:
            require(part.view.eq("known_station_temporal").all(), "all-region fit used in an unseen-region view")
            expected_rows = panel.loc[panel.year.isin(validation) & panel.station_id.isin(set(train.station_id)), "row_id"]
            require(set(part.row_id) == set(expected_rows), "known-station temporal view omits or adds eligible input rows")
        require(part.training_keys_sha256.eq(keys_hash(train)).all(), "prediction/fit training hashes disagree")
        for model in MODELS:
            reason = getattr(fit, model+"_skip_reason", "") if model.startswith("logistic") else getattr(fit, "hgb_skip_reason", "")
            model_available = model == "raw_cf" or (model == "train_prevalence" and len(train) > 0) or (
                model not in ("raw_cf", "train_prevalence") and pd.isna(reason))
            if model not in ("raw_cf", "train_prevalence") and reason == "":
                model_available = True
            expected_mask = available & model_available
            require(np.array_equal(part["p_"+model].notna().to_numpy(), expected_mask.to_numpy()),
                    f"unexplained prediction support mismatch for {fit.fold_id}/{model}")
        require(np.allclose(part.loc[available, "p_raw_cf"], part.loc[available, "raw_cf"]), "raw baseline changed")
        if len(train):
            require(np.allclose(part.loc[available, "p_train_prevalence"], train.y.mean()), "prevalence uses nontraining rows")
        fit_tables.append({"fold_id": fit.fold_id, "n_train": len(train), "n_positive": int(train.y.sum()),
                           "n_regions": train.region.nunique(), "n_stations": train.station_id.nunique(),
                           "training_keys_sha256": keys_hash(train), "training_hash_verified": True})
    try:
        tuning = pd.read_csv(root/"inner_tuning.csv")
    except pd.errors.EmptyDataError:
        tuning = pd.DataFrame(columns=["status", "fold_id"])
    evaluated = tuning.loc[tuning.status.eq("evaluated")]
    for row in evaluated.itertuples():
        train = train_by_fold[row.fold_id]
        inner_train, inner_test = train.loc[train.region.ne(row.inner_region)], train.loc[train.region.eq(row.inner_region)]
        require(row.training_keys_sha256 == keys_hash(inner_train), "inner training hash mismatch")
        require(row.n_train == len(inner_train) and row.n_test == len(inner_test), "inner tuning support mismatch")
        require(set(json.loads(row.training_years_json)) <= development, "held-out year used for tuning")
        require(json.loads(row.training_regions_json) == sorted(inner_train.region.unique().tolist()), "inner region membership mismatch")
        candidate = protocol["hgb_grid"][int(row.candidate_id)]
        require(row.max_leaf_nodes == candidate["max_leaf_nodes"] and row.l2_regularization == candidate["l2_regularization"],
                "inner candidate settings differ from frozen protocol")
    for fold_id, group in evaluated.groupby("fold_id"):
        candidate_sets = group.groupby("candidate_id").inner_region.apply(lambda x: tuple(sorted(x)))
        require(candidate_sets.nunique() == 1, "HGB candidates tuned on different inner-region folds")
        means = group.groupby("candidate_id").brier.mean()
        winner = min(i for i in means.index if means[i] <= means.min()+1e-12)
        require(np.array_equal(boolean(group.selected).to_numpy(), group.candidate_id.eq(winner).to_numpy()), "HGB selection differs from prespecified inner Brier rule")
        require(np.allclose(group.candidate_mean_region_brier, group.candidate_id.map(means)), "inner-region mean Brier mismatch")
    supports = []
    for (region, year), part in panel.groupby(["region", "year"]):
        known, below, usable = part.y.notna(), part.thermodynamic_below_ground_weight.gt(0), part.common_supported_audit
        supports.append({"region": region, "year": int(year), "n_input": len(part), "n_known": int(known.sum()),
            "n_positive": int(part.y.sum()), "n_unknown": int((~known).sum()), "n_stations": int(part.station_id.nunique()),
            "n_common_supported": int(usable.sum()), "n_common_known": int((usable & known).sum()),
            "n_common_positive": int(part.loc[usable, "y"].sum()), "n_below_model_ground": int(below.sum()),
            "n_known_below_model_ground": int((known & below).sum()),
            "n_positive_below_model_ground": int((part.y.eq(1) & below).sum()),
            "n_unsupported_other": int((~usable & ~below).sum())})
    matches, extrapolation = [], []
    for (view, region, year), part in predictions.groupby(["view", "region", "year"]):
        masks = part[["p_"+name for name in MODELS]].notna()
        known = part.y.notna()
        row = {"view": view, "region": region, "year": int(year), "n_input": len(part),
               "n_known": int(known.sum()), "all_five_masks_identical": bool(masks.eq(masks.iloc[:, 0], axis=0).all().all()),
               "n_all_five_known": int((masks.all(axis=1) & known).sum())}
        row.update({"n_scored_"+name: int((masks["p_"+name] & known).sum()) for name in MODELS})
        matches.append(row)
        for scope, rows in (("all_supported_reports", part), ("known_supported_reports", part.loc[known])):
            available = rows.n_extrapolated_features.notna()
            n = int(available.sum())
            for feature_scope in ("any_feature", "height_km", "temperature_c", "relative_humidity_water"):
                outside = (rows.n_extrapolated_features.gt(0) if feature_scope == "any_feature" else
                    rows.extrapolated_features_json.fillna("[]").map(lambda value: feature_scope in json.loads(value)))
                count = int((outside & available).sum())
                extrapolation.append({"view": view, "region": region, "year": int(year), "label_scope": scope,
                    "feature_scope": feature_scope, "n_evaluated_domain": n,
                    "n_outside_training_range": count, "outside_fraction": count/n if n else np.nan})
    full_calendar, calendar_summary = calendar_audit(coverage_path, observations_path)
    score_audit, score_counts = verify_scores(root, predictions, protocol, summary)
    require(set(calendar_summary["years"]) == development | validation, "calendar/model year mismatch")
    primary = predictions.loc[predictions.view.eq("region_temporal")]
    primary_known = primary.loc[primary.y.notna() & primary.p_logistic_thermo.notna()]
    audit_summary = {
        "status": "verified_saved_transfer_artifacts", "release_ready": False,
        "read_only_analysis": True, "model_refits": 0, "protocol_sha256": summary["protocol_sha256"],
        "audit_script_sha256": digest(__file__),
        "verified_artifact_sha256": {name: digest(root/name) for name in (
            "summary.json", "protocol.json", "predictions.csv.gz", "fits.csv", "inner_tuning.csv",
            "region_metrics.csv", "region_balanced_metrics.csv", "pairwise_region_metrics.csv",
            "pairwise_region_balanced_metrics.csv")},
        "input_sha256": summary["input_sha256"], "development_years": sorted(development),
        "validation_years": sorted(validation), "n_panel_rows": len(panel), "n_input_known": int(panel.y.notna().sum()),
        "n_common_known": int((common & panel.y.notna()).sum()), "n_verified_outer_fits": len(fits),
        "n_verified_inner_candidate_folds": len(evaluated), "prediction_key_duplicates": 0,
        "n_primary_regions_with_input": int(primary.region.nunique()),
        "n_primary_regions_with_thermal_scores": int(primary_known.region.nunique()),
        "primary_regions_with_input": sorted(primary.region.unique().tolist()),
        "primary_regions_with_thermal_scores": sorted(primary_known.region.unique().tolist()),
        "taiwan_heldout_input_rows": int(primary.region.str.lower().eq("taiwan").sum()),
        "all_five_prediction_masks_identical": bool(pd.DataFrame(matches).all_five_masks_identical.all()),
        "independent_saved_score_reconstruction": score_counts,
        "full_calendar": calendar_summary,
        "limitations": ["Saved artifacts cannot alone verify raw ERA5 interpolation; use the independent physical probe and source tests.",
                        "Training-key reconstruction verifies membership, not a replay of each fitted estimator.",
                        "Calendar bounds describe the visibility/weather fog proxy and do not establish cloud immersion truth.",
                        "No result-driven exclusions, model selection, or changes to the frozen protocol occur here."],
    }
    return {"audit_fit_membership.csv": pd.DataFrame(fit_tables), "audit_feature_support_by_region_year.csv": pd.DataFrame(supports),
            "audit_prediction_support.csv": pd.DataFrame(matches), "audit_extrapolation.csv": pd.DataFrame(extrapolation),
            "audit_full_calendar_bounds.csv": full_calendar, "audit_score_reconstruction.csv": score_audit}, audit_summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panel", type=Path)
    parser.add_argument("--transfer", type=Path)
    parser.add_argument("--coverage", required=True, type=Path)
    parser.add_argument("--observations", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--coverage-only", action="store_true")
    args = parser.parse_args()
    if args.coverage_only:
        table, summary = calendar_audit(args.coverage, args.observations)
        tables = {"audit_full_calendar_bounds.csv": table}
    else:
        if args.panel is None or args.transfer is None:
            parser.error("--panel and --transfer are required unless --coverage-only")
        require(args.out.resolve() != args.transfer.resolve(), "audit output must be separate from the source transfer directory")
        tables, summary = full_audit(args.panel, args.transfer, args.coverage, args.observations)
    args.out.mkdir(parents=True, exist_ok=True)
    for filename, frame in tables.items():
        frame.to_csv(args.out/filename, index=False)
    (args.out/"audit_summary.json").write_text(json.dumps(safe(summary), indent=2, allow_nan=False)+"\n")
    print(json.dumps(safe(summary), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
