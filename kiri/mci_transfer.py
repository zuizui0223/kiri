"""Frozen development and space/time transfer of thermodynamic MCI candidates.

Only 1995/2015 labels fit or select models. 2005/2018 labels enter metrics,
never preprocessing, model selection, early stopping, or refitting. Each
geographic fold withholds a whole region at every development date. A
separately marked known-station temporal test trains in all development
regions, so that secondary view is not evidence of unseen-region transfer.

All candidates share the exact same complete-case training and test support,
including the conservative model-ground thermodynamic mask. Missing labels
are retained for prediction/ascertainment audits, not converted to clear.
No final model or map is released by this evaluation module.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
from itertools import combinations
import json
from pathlib import Path
import warnings

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from kiri.mci_calibration import (_engineer_features, _json_safe, _numeric,
                                  _prepare_panel, _scores, EVALUATION_TARGET)


SCHEMA_VERSION = "mci-thermodynamic-transfer-1"
BASE_FEATURES = ("cf_logit", "height_km", "month_sin", "month_cos", "is_day")
THERMAL_SOURCES = ("temperature_k", "relative_humidity_water", "saturation_deficit_water_pa",
                   "cloud_liquid_kg_kg", "cloud_ice_kg_kg", "omega_pa_s")
THERMAL_FEATURES = ("temperature_c", "relative_humidity_water", "saturation_deficit_water_kpa",
                    "log1p_cloud_liquid_mg_kg", "log1p_cloud_ice_mg_kg", "omega_pa_s")
ALL_FEATURES = BASE_FEATURES + THERMAL_FEATURES
MODELS = ("raw_cf", "train_prevalence", "logistic_height", "logistic_thermo", "hgb_thermo")
METRICS = ("brier", "log_loss", "roc_auc", "pr_auc", "observed_frequency",
           "predicted_frequency", "bias", "station_month_diel_mae")


@dataclass(frozen=True)
class TransferConfig:
    development_years: tuple[int, ...] = (1995, 2015)
    validation_years: tuple[int, ...] = (2005, 2018)
    probability_clip: float = 1e-4
    logistic_c: float = 1.
    logistic_max_iter: int = 2000
    random_state: int = 20261214
    min_train_rows: int = 40
    min_train_class: int = 5
    min_train_regions: int = 3
    min_inner_train_regions: int = 2
    min_inner_evaluated_regions: int = 2
    hgb_learning_rate: float = .05
    hgb_max_iter: int = 150
    hgb_max_depth: int = 3
    hgb_min_samples_leaf: int = 20
    hgb_grid: tuple[tuple[int, float], ...] = ((7, 1.), (7, 10.), (15, 1.), (15, 10.))
    bootstrap_replicates: int = 2000

    def __post_init__(self):
        development, validation = set(self.development_years), set(self.validation_years)
        if not development or not validation or development & validation:
            raise ValueError("development and validation years must be nonempty and disjoint")
        if len(development) != len(self.development_years) or len(validation) != len(self.validation_years):
            raise ValueError("year lists must not contain duplicates")
        if not 0 < self.probability_clip < .5:
            raise ValueError("invalid probability clip")
        if self.min_train_regions < 3 or self.min_inner_train_regions < 2 or self.min_inner_evaluated_regions < 2:
            raise ValueError("nested geographic validation requires at least 3 training and 2 inner regions")
        for name in ("min_train_rows", "min_train_class", "logistic_max_iter", "hgb_max_iter",
                     "hgb_max_depth", "hgb_min_samples_leaf", "bootstrap_replicates"):
            if getattr(self, name) < 1:
                raise ValueError(f"{name} must be positive")
        if self.logistic_c <= 0 or self.hgb_learning_rate <= 0 or not self.hgb_grid:
            raise ValueError("invalid model settings")
        if any(leaves < 2 or penalty < 0 for leaves, penalty in self.hgb_grid):
            raise ValueError("invalid HGB candidate grid")


@dataclass
class TransferResult:
    predictions: pd.DataFrame
    fits: pd.DataFrame
    tuning: pd.DataFrame
    region_metrics: pd.DataFrame
    region_balanced_metrics: pd.DataFrame
    pairwise_region_metrics: pd.DataFrame
    pairwise_region_balanced_metrics: pd.DataFrame
    ascertainment: pd.DataFrame
    predictor_ascertainment: pd.DataFrame
    station_support: pd.DataFrame
    training_domains: pd.DataFrame
    metadata: dict


def _boolean(values: pd.Series, name: str) -> pd.Series:
    normalized = values.astype("string").str.strip().str.lower()
    result = normalized.map({"true": True, "false": False, "1": True, "0": False,
                             "1.0": True, "0.0": False})
    if (values.notna() & result.isna()).any():
        raise ValueError(f"{name} must contain booleans or 0/1")
    return result.fillna(False).astype(bool)


def _features(prepared, config):
    features = _engineer_features(prepared, config.probability_clip).loc[:, list(BASE_FEATURES)]
    t = _numeric(prepared, "temperature_k")
    rh = _numeric(prepared, "relative_humidity_water")
    liquid, ice = (_numeric(prepared, name) for name in ("cloud_liquid_kg_kg", "cloud_ice_kg_kg"))
    features["temperature_c"] = t.where(t.between(100., 400.)) - 273.15
    features["relative_humidity_water"] = rh.where(rh.ge(0))
    features["saturation_deficit_water_kpa"] = _numeric(prepared, "saturation_deficit_water_pa") / 1000.
    features["log1p_cloud_liquid_mg_kg"] = np.log1p(liquid.where(liquid.ge(0)) * 1e6)
    features["log1p_cloud_ice_mg_kg"] = np.log1p(ice.where(ice.ge(0)) * 1e6)
    features["omega_pa_s"] = _numeric(prepared, "omega_pa_s")
    return features.replace([np.inf, -np.inf], np.nan)


def _support(prepared, features):
    ground = _numeric(prepared, "thermodynamic_below_ground_weight")
    identity_valid = (prepared.station_id.notna() & prepared.region.notna() &
                      prepared.time.notna() & prepared.slot.notna() &
                      prepared.latitude.between(-90, 90) & prepared.longitude.between(-180, 180) &
                      np.isfinite(prepared.elevation_m))
    return (identity_valid & _boolean(prepared.thermodynamic_supported, "thermodynamic_supported") &
            ground.eq(0.) & np.isfinite(features).all(axis=1))


def _training_reason(train, config, *, inner=False):
    if train.region.nunique() < (config.min_inner_train_regions if inner else config.min_train_regions):
        return "insufficient_training_regions"
    if len(train) < config.min_train_rows:
        return "insufficient_training_rows"
    if min(int(train.y.sum()), len(train) - int(train.y.sum())) < config.min_train_class:
        return "insufficient_training_class_count"
    return ""


def _training_hash(train):
    keys = sorted(f"{row.station_id}|{row.slot.isoformat()}" for row in train.itertuples())
    return hashlib.sha256("\n".join(keys).encode()).hexdigest()


def _hgb(config, candidate):
    return HistGradientBoostingClassifier(
        loss="log_loss", max_bins=255, categorical_features=None, class_weight=None,
        learning_rate=config.hgb_learning_rate, max_iter=config.hgb_max_iter,
        max_depth=config.hgb_max_depth, min_samples_leaf=config.hgb_min_samples_leaf,
        max_leaf_nodes=candidate[0], l2_regularization=candidate[1],
        early_stopping=False, random_state=config.random_state,
    )


def _tune_hgb(train, features, config, fold_id):
    """Every candidate sees the same eligible inner training/test rows."""
    rows = []
    eligible = []
    for region in sorted(train.region.unique()):
        inner_train = train.loc[train.region.ne(region)]
        inner_test = train.loc[train.region.eq(region)]
        reason = _training_reason(inner_train, config, inner=True)
        if not reason and len(inner_test):
            eligible.append((region, inner_train, inner_test))
        else:
            rows.append({"fold_id": fold_id, "inner_region": region, "candidate_id": -1,
                         "status": "skipped", "skip_reason": reason or "no_inner_test_rows",
                         "selected": False, "n_train": len(inner_train), "n_test": len(inner_test)})
    if len(eligible) < config.min_inner_evaluated_regions:
        return None, rows, "insufficient_inner_evaluated_regions"
    scores = []
    for candidate_id, candidate in enumerate(config.hgb_grid):
        fold_scores = []
        for region, inner_train, inner_test in eligible:
            model = _hgb(config, candidate)
            model.fit(features.loc[inner_train.index, list(ALL_FEATURES)], inner_train.y.to_numpy(int))
            probability = model.predict_proba(features.loc[inner_test.index, list(ALL_FEATURES)])[:, 1]
            score = float(np.mean((probability - inner_test.y.to_numpy()) ** 2))
            fold_scores.append(score)
            rows.append({"fold_id": fold_id, "inner_region": region, "candidate_id": candidate_id,
                         "max_leaf_nodes": candidate[0], "l2_regularization": candidate[1],
                         "status": "evaluated", "skip_reason": "", "selected": False,
                         "n_train": len(inner_train), "n_test": len(inner_test),
                         "n_train_regions": int(inner_train.region.nunique()),
                         "training_years_json": json.dumps(sorted(int(v) for v in inner_train.year.unique())),
                         "training_regions_json": json.dumps(sorted(inner_train.region.unique())),
                         "training_keys_sha256": _training_hash(inner_train), "brier": score})
        scores.append(float(np.mean(fold_scores)))
    best = next(i for i, value in enumerate(scores) if value <= min(scores) + 1e-12)
    for row in rows:
        row["selected"] = row["candidate_id"] == best
        if row["candidate_id"] >= 0:
            row["candidate_mean_region_brier"] = scores[row["candidate_id"]]
    return config.hgb_grid[best], rows, ""


def _fit_bundle(train, features, config, fold_id):
    reason = _training_reason(train, config)
    fitted = {"train_prevalence": float(train.y.mean()) if len(train) else np.nan}
    record = {"fold_id": fold_id, "n_train": len(train), "n_train_common": len(train),
              "n_train_positive": int(train.y.sum()), "n_train_negative": int(len(train)-train.y.sum()),
              "n_train_regions": int(train.region.nunique()), "n_train_stations": int(train.station_id.nunique()),
              "training_years_json": json.dumps(sorted(int(v) for v in train.year.unique())),
              "training_regions_json": json.dumps(sorted(train.region.unique())),
              "training_keys_sha256": _training_hash(train), "training_skip_reason": reason,
              "prevalence": fitted["train_prevalence"], "hgb_skip_reason": reason,
              "hgb_selected_json": None}
    tuning = []
    for name, names in (("logistic_height", BASE_FEATURES), ("logistic_thermo", ALL_FEATURES)):
        record[name + "_skip_reason"] = reason
        if reason:
            continue
        model = Pipeline([
            ("scale", StandardScaler()),
            ("logistic", LogisticRegression(C=config.logistic_c, solver="lbfgs",
                max_iter=config.logistic_max_iter, class_weight=None, random_state=config.random_state)),
        ])
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("error", ConvergenceWarning)
                model.fit(features.loc[train.index, list(names)], train.y.to_numpy(int))
            fitted[name] = model
        except ConvergenceWarning:
            record[name + "_skip_reason"] = "logistic_did_not_converge"
    if not reason:
        candidate, tuning, hgb_reason = _tune_hgb(train, features, config, fold_id)
        record["hgb_skip_reason"] = hgb_reason
        if candidate is not None:
            fitted["hgb_thermo"] = _hgb(config, candidate).fit(
                features.loc[train.index, list(ALL_FEATURES)], train.y.to_numpy(int))
            record["hgb_selected_json"] = json.dumps({"max_leaf_nodes": candidate[0],
                                                       "l2_regularization": candidate[1]})
    return fitted, record, tuning


def _predict(pool, train, features, fitted, view, fold_id):
    result = pool.copy()
    result["view"] = view
    result["fold_id"] = fold_id
    result["station_seen_in_training"] = result.station_id.isin(set(train.station_id))
    result["training_keys_sha256"] = _training_hash(train)
    for name in MODELS:
        result["p_"+name] = np.nan
    supported = result.common_supported
    ids = result.index[supported]
    result.loc[ids, "p_raw_cf"] = result.loc[ids, "raw_cf"]
    result.loc[ids, "p_train_prevalence"] = fitted["train_prevalence"]
    for name, names in (("logistic_height", BASE_FEATURES), ("logistic_thermo", ALL_FEATURES),
                        ("hgb_thermo", ALL_FEATURES)):
        if name in fitted and len(ids):
            result.loc[ids, "p_"+name] = fitted[name].predict_proba(features.loc[ids, list(names)])[:, 1]
    result["n_extrapolated_features"] = pd.Series(pd.NA, index=result.index, dtype="Int64")
    result["extrapolated_features_json"] = None
    if len(train) and len(ids):
        lower, upper = features.loc[train.index].min(), features.loc[train.index].max()
        outside = features.loc[ids].lt(lower) | features.loc[ids].gt(upper)
        result.loc[ids, "n_extrapolated_features"] = outside.sum(axis=1).astype("Int64")
        result.loc[ids, "extrapolated_features_json"] = outside.apply(
            lambda row: json.dumps([name for name in ALL_FEATURES if row[name]]), axis=1)
    return result


def _periods(group):
    yield "all", group
    for year, part in group.groupby("year"):
        yield str(int(year)), part


def _metric_scores(part, column, config):
    scores = _scores(part.y, part[column], config.probability_clip)
    bins = part.groupby(["station_id", "month", "diel"]).agg(
        observed=("y", "mean"), predicted=(column, "mean"))
    scores["station_month_diel_mae"] = float((bins.predicted-bins.observed).abs().mean()) if len(bins) else np.nan
    return scores


def _metrics(predictions, config):
    rows, pairs = [], []
    for (view, region), group in predictions.groupby(["view", "region"]):
        for period, sub in _periods(group):
            known = sub.loc[sub.y.notna()]
            for model in MODELS:
                evaluated = known.dropna(subset=["p_"+model])
                if evaluated.empty:
                    continue
                rows.append({"view": view, "region": region, "period": period, "model": model,
                    "n_input": len(sub), "n_known": len(known), "n_scored": len(evaluated),
                    "n_positive": int(evaluated.y.sum()), "n_stations": int(evaluated.station_id.nunique()),
                    **_metric_scores(evaluated, "p_"+model, config)})
            for a, b in combinations(MODELS, 2):
                matched = known.dropna(subset=["p_"+a, "p_"+b])
                if matched.empty:
                    continue
                sa, sb = (_metric_scores(matched, "p_"+name, config) for name in (a, b))
                row = {"view": view, "region": region, "period": period, "model_a": a,
                       "model_b": b, "n_matched": len(matched)}
                for metric in ("brier", "log_loss", "roc_auc", "pr_auc", "station_month_diel_mae"):
                    row[metric+"_a"], row[metric+"_b"] = sa[metric], sb[metric]
                    row[metric+"_b_minus_a"] = sb[metric]-sa[metric]
                pairs.append(row)
    details = pd.DataFrame(rows)
    balanced = []
    if len(details):
        for (view, period, model), group in details.groupby(["view", "period", "model"]):
            balanced.append({"view": view, "period": period, "model": model,
                "n_regions": len(group), "n_scored": int(group.n_scored.sum()),
                "n_roc_auc_regions": int(group.roc_auc.notna().sum()),
                "n_pr_auc_regions": int(group.pr_auc.notna().sum()),
                **{metric: float(group[metric].mean()) for metric in METRICS}})
    paired = pd.DataFrame(pairs)
    pair_summary = []
    rng = np.random.default_rng(config.random_state)
    if len(paired):
        for (view, period, a, b), group in paired.groupby(["view", "period", "model_a", "model_b"]):
            row = {"view": view, "period": period, "model_a": a, "model_b": b,
                   "n_regions": len(group), "n_matched": int(group.n_matched.sum()),
                   "n_regions_brier_improved": int(group.brier_b_minus_a.lt(0).sum())}
            for column in paired:
                if column.endswith(("_a", "_b", "_b_minus_a")) and column not in ("model_a", "model_b"):
                    row[column] = float(group[column].mean())
            values = group.brier_b_minus_a.to_numpy(float)
            row["brier_difference_region_bootstrap_lower"] = np.nan
            row["brier_difference_region_bootstrap_upper"] = np.nan
            if len(values) >= 3:
                boot = rng.choice(values, size=(config.bootstrap_replicates, len(values)), replace=True).mean(axis=1)
                row["brier_difference_region_bootstrap_lower"], row["brier_difference_region_bootstrap_upper"] = (
                    float(v) for v in np.quantile(boot, [.025, .975]))
            row["uncertainty_unit"] = "whole region; exploratory small-region percentile interval"
            pair_summary.append(row)
    return details, pd.DataFrame(balanced), paired, pd.DataFrame(pair_summary)


def _ascertainment(prepared, features):
    data = prepared.assign(_known=prepared.y.notna().astype(int),
                           _unknown=prepared.y.isna().astype(int), _positive=prepared.y.fillna(0))
    table = data.groupby(["region", "station_id", "year", "month", "diel"],
                         dropna=False, as_index=False).agg(
        n_input=("row_id", "size"), n_known=("_known", "sum"), n_unknown=("_unknown", "sum"),
        n_positive=("_positive", "sum"), n_common_supported=("common_supported", "sum"))
    table["ascertainment_fraction"] = table.n_known/table.n_input
    table["known_label_frequency"] = table.n_positive/table.n_known.replace(0, np.nan)
    table["lower_frequency_input_rows"] = table.n_positive/table.n_input
    table["upper_frequency_input_rows"] = (table.n_positive+table.n_unknown)/table.n_input
    stats = []
    for (region, year, known), group in data.groupby(["region", "year", "_known"], dropna=False):
        for name in ALL_FEATURES:
            values = features.loc[group.index, name].dropna()
            stats.append({"region": region, "year": year, "label_known": bool(known), "feature": name,
                          "n_input": len(group), "n_finite": len(values),
                          "mean": float(values.mean()), "median": float(values.median()),
                          "q10": float(values.quantile(.1)), "q90": float(values.quantile(.9))})
    return table, pd.DataFrame(stats)


def _station_support(prepared, config):
    rows = []
    for station, station_rows in prepared.groupby("station_id"):
        development = station_rows.loc[station_rows.year.isin(config.development_years)]
        reference = development.sort_values("slot").iloc[0] if len(development) else None
        for year, group in station_rows.groupby("year"):
            distance, elevation_difference = np.nan, np.nan
            if reference is not None:
                lat, lon = np.deg2rad(group.latitude), np.deg2rad(group.longitude)
                lat0, lon0 = np.deg2rad(reference.latitude), np.deg2rad(reference.longitude)
                hav = np.sin((lat-lat0)/2)**2 + np.cos(lat)*np.cos(lat0)*np.sin((lon-lon0)/2)**2
                distance = float((6371.0088*2*np.arcsin(np.sqrt(hav.clip(0, 1)))).max())
                elevation_difference = float((group.elevation_m-reference.elevation_m).abs().max())
            delta = _numeric(group, "station_minus_dsm_m")
            rows.append({"station_id": station, "region": group.region.iloc[0], "year": int(year),
                "n_input": len(group), "n_known": int(group.y.notna().sum()),
                "n_positive": int(group.y.sum()), "n_common_supported": int(group.common_supported.sum()),
                "n_common_known": int((group.common_supported & group.y.notna()).sum()),
                "seen_in_development_input": bool(len(development)),
                "latitude_min": float(group.latitude.min()), "latitude_max": float(group.latitude.max()),
                "longitude_min": float(group.longitude.min()), "longitude_max": float(group.longitude.max()),
                "elevation_m_min": float(group.elevation_m.min()), "elevation_m_max": float(group.elevation_m.max()),
                "coordinate_change_from_development_km_max": distance,
                "elevation_change_from_development_m_max": elevation_difference,
                "coordinate_drift_flag": bool(np.isfinite(distance) and distance > 2),
                "elevation_drift_flag": bool(np.isfinite(elevation_difference) and elevation_difference > 100),
                "station_minus_dsm_abs_max_m": float(delta.abs().max())})
    return pd.DataFrame(rows)


def evaluate_transfer(panel: pd.DataFrame, *, config: TransferConfig | None = None) -> TransferResult:
    """Evaluate locked candidates without ever training on validation-year labels."""
    config = config or TransferConfig()
    required = set(THERMAL_SOURCES) | {"height_above_model_m", "thermodynamic_supported",
                                     "thermodynamic_below_ground_weight"}
    missing = sorted(required-set(panel.columns))
    if missing:
        raise ValueError("missing transfer predictors: " + ", ".join(missing))
    prepared, _ = _prepare_panel(panel)
    observed_years = set(int(v) for v in prepared.year.dropna().unique())
    declared = set(config.development_years) | set(config.validation_years)
    if observed_years-declared:
        raise ValueError(f"input contains undeclared years: {sorted(observed_years-declared)}")
    if not set(config.development_years).issubset(observed_years):
        raise ValueError("not all development years have input rows")
    if not set(config.validation_years).issubset(observed_years):
        raise ValueError("not all validation years have input rows")
    features = _features(prepared, config)
    prepared["common_supported"] = _support(prepared, features)
    prepared["label_known"] = prepared.y.notna()
    development = prepared.loc[prepared.year.isin(config.development_years)]
    validation = prepared.loc[prepared.year.isin(config.validation_years)]
    train_pool = development.loc[development.common_supported & development.label_known]
    regions = sorted(prepared.region.dropna().unique())
    predictions, fit_rows, tuning_rows, domains = [], [], [], []
    for held_out in regions + [None]:
        fold_id = "all_development_regions" if held_out is None else "outside_" + held_out
        train = train_pool if held_out is None else train_pool.loc[train_pool.region.ne(held_out)]
        fitted, fit_record, tuning = _fit_bundle(train, features, config, fold_id)
        fit_rows.append(fit_record)
        tuning_rows.extend(tuning)
        for name in ALL_FEATURES:
            values = features.loc[train.index, name]
            domains.append({"fold_id": fold_id, "feature": name, "n_train": len(train),
                            "minimum": float(values.min()), "maximum": float(values.max()),
                            "mean": float(values.mean()), "std": float(values.std(ddof=0))})
        if held_out is None:
            # This view has exactly the station identities supported in fitting.
            tests = [("known_station_temporal", validation.loc[validation.station_id.isin(set(train.station_id))])]
        else:
            tests = [("development_region", development.loc[development.region.eq(held_out)]),
                     ("region_temporal", validation.loc[validation.region.eq(held_out)])]
        for view, pool in tests:
            if len(pool):
                predictions.append(_predict(pool, train, features, fitted, view, fold_id))
    predicted = pd.concat(predictions, ignore_index=True) if predictions else pd.DataFrame()
    detailed, balanced, pairs, paired_balanced = _metrics(predicted, config)
    ascertainment, predictor_ascertainment = _ascertainment(prepared, features)
    fits = pd.DataFrame(fit_rows)
    n_primary_learned = int(((detailed.view == "region_temporal") & detailed.period.eq("all") &
                            detailed.model.isin(("logistic_height", "logistic_thermo", "hgb_thermo"))).sum()) if len(detailed) else 0
    metadata = {
        "schema_version": SCHEMA_VERSION, "release_ready": False, "final_refit": False,
        "status": "space_time_transfer_evaluated" if n_primary_learned else "insufficient_learned_transfer_support",
        "evaluation_target": EVALUATION_TARGET,
        "development_years": list(config.development_years), "validation_years": list(config.validation_years),
        "config": asdict(config), "candidate_models": list(MODELS),
        "base_features": list(BASE_FEATURES), "thermal_features": list(THERMAL_FEATURES),
        "n_input": len(prepared), "n_known_labels": int(prepared.label_known.sum()),
        "n_unknown_labels": int((~prepared.label_known).sum()),
        "n_common_supported": int(prepared.common_supported.sum()),
        "n_common_known": int((prepared.common_supported & prepared.label_known).sum()),
        "n_development_common_known": len(train_pool),
        "n_validation_common_known": int((validation.common_supported & validation.label_known).sum()),
        "n_primary_learned_region_folds": n_primary_learned,
        "n_input_stations": int(prepared.station_id.nunique()), "regions": regions,
        "support": "Identical complete-case training and test rows for every candidate, including raw/prevalence controls; above all contributing ERA5 model-ground corners.",
        "unknown_labels": "Retained in prediction and ascertainment tables; excluded from all fitting and scores.",
        "model_selection": "Only HGB settings selected, by nested training-region Brier; no validation-year or outer-region label use. Early stopping disabled.",
        "class_weighting": "none", "row_weighting": "one sampled station-slot row",
        "views": {
            "development_region": "Leave-region-out in development years; development evidence, not an untouched temporal test.",
            "region_temporal": "Primary: exclude test region from development training and evaluate only withheld years.",
            "known_station_temporal": "Secondary: all development regions in training, only training-supported station IDs in withheld years.",
        },
        "frequency_metric": "Within-region mean of station-month-diel absolute frequency errors among ascertainable supported input reports.",
        "pairwise_sign": "b_minus_a; negative Brier/log-loss/frequency-MAE differences favor model_b",
        "uncertainty": "Prespecified fixed-seed whole-region percentile bootstrap; exploratory small-region interval, not iid hourly uncertainty.",
        "warnings": [
            "Input-row missingness bounds exclude absent calendar reports; use upstream full-calendar coverage for those denominators.",
            "Visibility/weather labels are conditional proxies; direct forest immersion validation remains separate.",
            "Withheld years include changed weather reporting systems; temporal score differences may reflect ascertainment changes.",
            "The thermodynamic common-support restriction changes the target subset; compare candidates only within these tables.",
            "No station ID, observed humidity, or outcome-derived geographic correction is a predictor.",
            "No paired 90 m terrain validation, complete climate normal, duration, trend, or fog-water yield is established.",
        ],
    }
    return TransferResult(predicted, fits, pd.DataFrame(tuning_rows), detailed, balanced, pairs,
                          paired_balanced, ascertainment, predictor_ascertainment,
                          _station_support(prepared, config), pd.DataFrame(domains), metadata)


def write_transfer(result: TransferResult, out_dir) -> None:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    tables = {"predictions.csv.gz": result.predictions, "fits.csv": result.fits,
        "inner_tuning.csv": result.tuning, "region_metrics.csv": result.region_metrics,
        "region_balanced_metrics.csv": result.region_balanced_metrics,
        "pairwise_region_metrics.csv": result.pairwise_region_metrics,
        "pairwise_region_balanced_metrics.csv": result.pairwise_region_balanced_metrics,
        "ascertainment.csv": result.ascertainment,
        "predictor_ascertainment.csv": result.predictor_ascertainment,
        "station_support.csv": result.station_support, "training_domains.csv": result.training_domains}
    for filename, frame in tables.items():
        frame.to_csv(out/filename, index=False)
    summary = dict(result.metadata)
    summary["region_balanced_metrics"] = result.region_balanced_metrics.to_dict(orient="records")
    summary["pairwise_region_balanced_metrics"] = result.pairwise_region_balanced_metrics.to_dict(orient="records")
    (out/"summary.json").write_text(json.dumps(_json_safe(summary), indent=2, allow_nan=False)+"\n", encoding="utf-8")
