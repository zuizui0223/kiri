"""Provisional, geographically held-out calibration of MCI observation panels.

ERA5 cloud fraction is an input, not an observed local immersion frequency.
This module estimates a binary station-report outcome. Unknown outcomes are
excluded from fitting and scoring, and their coverage is reported separately.
The rates therefore describe ascertainable sampled reports, not a complete
1991--2020 time climatology or a validated 90 m spatial resolution.

All logistic settings are fixed before outer leave-one-region-out evaluation.
Predictor transforms that require fitting use training data only. Station and
region identifiers are used for separation and reporting, never as predictors.
No model is selected by its outer scores. All eligible evaluated models may be
refitted for future use; those fits and their predictions are not validation.

The required input fields are station_id, region, time (UTC), latitude,
longitude, elevation_m, y (0/1/unknown), and raw_cf (0..1). Optional slot is the
nominal feature time; station_id+slot must be unique, even if report times
differ. Month, year and fallback solar day/night use slot when available and
otherwise time. Optional is_day supplies the declared nominal-slot daylight
classification. The actual report time remains unchanged for offset audits.
Terrain candidates require height_above_model_m, upslope_wind (u*dzdx+v*dzdy),
wind_speed and terrain_slope. Slope units must be consistent across training
and prediction. Missing terrain is not imputed from held-out locations.
Optional lowest_level_cf supplies a separate, uncalibrated lowest-model-level
baseline. Missing or invalid values are unsupported, never filled from raw_cf.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from itertools import combinations
import json
from pathlib import Path
import warnings

import joblib
import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


SCHEMA_VERSION = "mci-calibration-1"
REQUIRED_COLUMNS = ("station_id", "region", "time", "latitude", "longitude",
                    "elevation_m", "y", "raw_cf")
EVALUATION_TARGET = (
    "Binary cloud/fog outcome among ascertainable sampled station reports; "
    "unknown labels are excluded, not interpreted as clear. These scores are "
    "not full-calendar immersion frequencies."
)
SCORE_COLUMNS = ("brier", "log_loss", "roc_auc", "pr_auc", "observed_frequency",
                 "predicted_frequency", "bias")


@dataclass(frozen=True)
class CalibrationConfig:
    """Prespecified pilot settings; changing these requires a new run record."""

    probability_clip: float = 1e-4
    logistic_c: float = 1.0
    max_iter: int = 2000
    random_state: int = 20261214
    min_train_rows: int = 40
    min_train_class: int = 5
    min_context_group_rows: int = 10
    min_context_months: int = 3
    min_final_evaluated_regions: int = 2
    fit_final: bool = True

    def __post_init__(self):
        if not 0 < self.probability_clip < 0.5:
            raise ValueError("probability_clip must be between 0 and 0.5")
        if self.logistic_c <= 0 or self.max_iter < 1:
            raise ValueError("invalid logistic settings")
        for key in ("min_train_rows", "min_train_class", "min_context_group_rows",
                    "min_context_months", "min_final_evaluated_regions"):
            if getattr(self, key) < 1:
                raise ValueError(f"{key} must be positive")
        if self.min_final_evaluated_regions < 2:
            raise ValueError("final models require evaluation in at least two regions")


@dataclass(frozen=True)
class _ModelSpec:
    name: str
    base_features: tuple[str, ...]
    required_sources: tuple[str, ...] = ()
    use_context: bool = False
    require_context: bool = False
    support_features: tuple[str, ...] = ()
    evaluation_only: bool = False


MODEL_SPECS = (
    _ModelSpec("logistic_cf", ("cf_logit",)),
    _ModelSpec("logistic_cf_context", ("cf_logit",), use_context=True,
               require_context=True),
    _ModelSpec("logistic_height", ("cf_logit", "height_km"),
               ("height_above_model_m",), use_context=True),
    _ModelSpec("logistic_height_terrain_support", ("cf_logit", "height_km"),
               ("height_above_model_m", "upslope_wind", "wind_speed", "terrain_slope"),
               use_context=True,
               support_features=("upslope_wind", "wind_speed", "terrain_slope", "slope_wind"),
               evaluation_only=True),
    _ModelSpec("logistic_terrain", ("cf_logit", "height_km", "upslope_wind",
                                   "wind_speed", "terrain_slope", "slope_wind"),
               ("height_above_model_m", "upslope_wind", "wind_speed", "terrain_slope"),
               use_context=True),
)
FIXED_BASELINES = ("raw_cf", "lowest_level_cf")
MODEL_NAMES = FIXED_BASELINES + tuple(spec.name for spec in MODEL_SPECS)


def _numeric(data: pd.DataFrame, name: str) -> pd.Series:
    if name not in data:
        return pd.Series(np.nan, index=data.index, dtype=float)
    values = pd.to_numeric(data[name], errors="coerce")
    return pd.Series(values.to_numpy(dtype=float, na_value=np.nan), index=data.index)


def _timestamps(values: pd.Series) -> pd.Series:
    return pd.to_datetime(values, utc=True, errors="coerce", format="mixed")


def _day_indicator(data: pd.DataFrame) -> pd.Series:
    """Use declared day/night, filling missing values with the MCI solar rule."""
    result = pd.Series(np.nan, index=data.index, dtype=float)
    if "is_day" in data:
        value = data.is_day.astype("string").str.strip().str.lower()
        result = value.map({"true": 1., "false": 0., "1": 1., "0": 0.,
                            "1.0": 1., "0.0": 0., "day": 1., "night": 0.})
        invalid = data.is_day.notna() & value.ne("") & result.isna()
        if invalid.any():
            raise ValueError("is_day contains values other than boolean, 0/1, or day/night")
        result = result.astype(float)
        if result.notna().all():
            return result
    time_column = "slot" if "slot" in data else "time"
    if not {time_column, "longitude", "latitude"}.issubset(data.columns):
        return result
    t = _timestamps(data[time_column])
    lon, lat = _numeric(data, "longitude"), _numeric(data, "latitude")
    hour = t.dt.hour + t.dt.minute / 60.
    g = 2 * np.pi / 365. * (t.dt.day_of_year - 1 + (hour - 12) / 24.)
    eq = 229.18 * (.000075 + .001868 * np.cos(g) - .032077 * np.sin(g)
                   - .014615 * np.cos(2 * g) - .040849 * np.sin(2 * g))
    dec = (.006918 - .399912 * np.cos(g) + .070257 * np.sin(g)
           - .006758 * np.cos(2 * g) + .000907 * np.sin(2 * g)
           - .002697 * np.cos(3 * g) + .00148 * np.sin(3 * g))
    ha = np.deg2rad((hour * 60 + eq + 4 * lon) / 4 - 180)
    phi = np.deg2rad(lat)
    sin_altitude = np.sin(phi) * np.sin(dec) + np.cos(phi) * np.cos(dec) * np.cos(ha)
    solar_day = (sin_altitude > 0).astype(float)
    valid = t.notna() & lat.between(-90, 90) & lon.between(-180, 180)
    solar_day = solar_day.where(valid)
    return result.fillna(solar_day)


def _engineer_features(data: pd.DataFrame, clip: float) -> pd.DataFrame:
    """Deterministic transforms only; no information is learned here."""
    cf = _numeric(data, "raw_cf")
    cf = cf.where(cf.between(0, 1))
    clipped = cf.clip(clip, 1 - clip)
    month = _numeric(data, "month")
    time_column = "slot" if "slot" in data else "time"
    if time_column in data:
        month = _timestamps(data[time_column]).dt.month
    month = month.where(month.between(1, 12) & month.eq(np.floor(month)))
    wind = _numeric(data, "wind_speed").where(lambda x: x >= 0)
    slope = _numeric(data, "terrain_slope").where(lambda x: x >= 0)
    return pd.DataFrame({
        "cf_logit": np.log(clipped / (1 - clipped)),
        "height_km": _numeric(data, "height_above_model_m") / 1000.,
        "upslope_wind": _numeric(data, "upslope_wind"),
        "wind_speed": wind,
        "terrain_slope": slope,
        "slope_wind": slope * wind,
        "month_sin": np.sin(2 * np.pi * (month - 1) / 12.),
        "month_cos": np.cos(2 * np.pi * (month - 1) / 12.),
        "is_day": _day_indicator(data),
    }, index=data.index).replace([np.inf, -np.inf], np.nan)


def _complete(features: pd.DataFrame, names) -> pd.Series:
    return pd.Series(np.isfinite(features.loc[:, list(names)].to_numpy(float)).all(axis=1),
                     index=features.index)


def _context_features(train: pd.DataFrame, config: CalibrationConfig) -> tuple[str, ...]:
    """Availability decisions use outer-training rows only, never test labels."""
    names = []
    months = train.month.value_counts()
    if (len(months) >= config.min_context_months
            and months.min() >= config.min_context_group_rows):
        names.extend(("month_sin", "month_cos"))
    diel = train.is_day.value_counts()
    if len(diel) == 2 and diel.min() >= config.min_context_group_rows:
        names.append("is_day")
    return tuple(names)


@dataclass
class CalibratedModel:
    """A final refit for prediction, stored separately from validation scores."""

    name: str
    features: tuple[str, ...]
    pipeline: Pipeline
    probability_clip: float
    metadata: dict = field(default_factory=dict)

    def predict_proba(self, panel: pd.DataFrame) -> np.ndarray:
        """Return P(y=1), NaN where required predictors are unsupported.

        No label, station identity or region identity is used by this method.
        For context models, supply month/is_day or slot/time and coordinates.
        A supplied slot is the meteorological context time; time remains the
        actual reporting time and may be on the other side of a date boundary.
        """
        features = _engineer_features(panel, self.probability_clip)
        valid = _complete(features, self.features)
        probability = np.full(len(panel), np.nan)
        if valid.any():
            probability[valid.to_numpy()] = self.pipeline.predict_proba(
                features.loc[valid, list(self.features)])[:, 1]
        return probability


@dataclass
class CalibrationResult:
    predictions: pd.DataFrame
    fold_metrics: pd.DataFrame
    frequency_metrics: pd.DataFrame
    region_balanced_metrics: pd.DataFrame
    pairwise_metrics: pd.DataFrame
    pairwise_region_balanced_metrics: pd.DataFrame
    coverage: pd.DataFrame
    metadata: dict
    final_models: dict[str, CalibratedModel]


def _prepare_panel(panel: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    missing = sorted(set(REQUIRED_COLUMNS) - set(panel.columns))
    if missing:
        raise ValueError("missing required columns: " + ", ".join(missing))
    data = panel.copy().reset_index(drop=True)
    data["row_id"] = np.arange(len(data), dtype=np.int64)
    for name in ("station_id", "region"):
        data[name] = data[name].astype("string").str.strip().replace("", pd.NA)
    y = _numeric(data, "y")
    invalid_y = data.y.notna() & (~y.isin((0., 1.)))
    if invalid_y.any():
        raise ValueError("y must be 0, 1, or missing; unknown outcomes must be nullable")
    data["y"] = y
    data["time"] = _timestamps(data.time)
    identity = "slot" if "slot" in data else "time"
    if "slot" in data:
        data["slot"] = _timestamps(data.slot)
    else:
        data["slot"] = data.time
    keys_ok = data.station_id.notna() & data[identity].notna()
    if data.loc[keys_ok].duplicated(["station_id", identity]).any():
        raise ValueError(f"duplicate station_id+{identity}; choose one report per nominal slot upstream")
    counts = data.dropna(subset=["station_id", "region"]).groupby("station_id").region.nunique()
    if (counts > 1).any():
        raise ValueError("a station must belong to exactly one region to prevent spatial leakage")
    for name in ("latitude", "longitude", "elevation_m", "raw_cf"):
        data[name] = _numeric(data, name)
    if "label_reason" not in data:
        data["label_reason"] = "unspecified"
    data["label_reason"] = data.label_reason.astype("string").fillna("unspecified")
    data["month"] = data.slot.dt.month
    data["year"] = data.slot.dt.year
    data["is_day"] = _day_indicator(data)
    data["diel"] = np.where(data.is_day.eq(1), "day",
                            np.where(data.is_day.eq(0), "night", "unknown"))
    reasons = (
        (data.station_id.isna(), "missing_station_id"),
        (data.region.isna(), "missing_region"),
        (data.time.isna() | data.slot.isna(), "invalid_time_or_slot"),
        (~data.latitude.between(-90, 90) | ~data.longitude.between(-180, 180),
         "invalid_coordinates"),
        (~np.isfinite(data.elevation_m), "missing_elevation"),
        (data.y.isna(), "unknown_label"),
        (~data.raw_cf.between(0, 1), "invalid_or_missing_raw_cf"),
    )
    data["exclusion_reason"] = np.select([a.to_numpy(bool) for a, _ in reasons],
                                         [b for _, b in reasons], default="")
    data["core_eligible"] = data.exclusion_reason.eq("")
    return data, data.loc[data.core_eligible].copy()


def _scores(y, p, clip: float) -> dict:
    y, p = np.asarray(y, float), np.asarray(p, float)
    if len(y) == 0:
        return {name: np.nan for name in SCORE_COLUMNS}
    q = np.clip(p, clip, 1 - clip)
    both_classes = len(np.unique(y)) == 2
    return {
        "brier": float(np.mean((p - y) ** 2)),
        "log_loss": float(-np.mean(y * np.log(q) + (1 - y) * np.log(1 - q))),
        "roc_auc": float(roc_auc_score(y, p)) if both_classes else np.nan,
        "pr_auc": float(average_precision_score(y, p)) if both_classes else np.nan,
        "observed_frequency": float(np.mean(y)),
        "predicted_frequency": float(np.mean(p)),
        "bias": float(np.mean(p - y)),
    }


def _fit_model(name, names, features, data, config) -> CalibratedModel:
    pipeline = Pipeline([
        ("scale", StandardScaler()),
        ("logistic", LogisticRegression(
            C=config.logistic_c, solver="lbfgs", max_iter=config.max_iter,
            class_weight=None, random_state=config.random_state)),
    ])
    # A failure to converge must not silently become an evaluated model.
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        pipeline.fit(features.loc[data.index, list(names)], data.y.to_numpy(int))
    return CalibratedModel(name, tuple(names), pipeline, config.probability_clip)


def _training_support(data, features, spec, config, source_columns):
    missing = sorted(set(spec.required_sources) - source_columns)
    base_ok = _complete(features.loc[data.index], spec.base_features + spec.support_features)
    base_train = data.loc[base_ok]
    context = _context_features(base_train, config) if spec.use_context else ()
    names = spec.base_features + context
    valid = _complete(features.loc[data.index], names + spec.support_features)
    train = data.loc[valid]
    n_pos = int(train.y.sum())
    n_neg = len(train) - n_pos
    reason = ""
    if missing:
        reason = "missing_columns:" + ",".join(missing)
    elif len(data) == 0:
        reason = "no_training_regions"
    elif len(train) == 0:
        reason = "no_training_predictor_support"
    elif n_pos == 0 or n_neg == 0:
        reason = "training_single_class"
    elif len(train) < config.min_train_rows:
        reason = "insufficient_training_rows"
    elif min(n_pos, n_neg) < config.min_train_class:
        reason = "insufficient_training_class_count"
    elif spec.require_context and not context:
        reason = "no_supported_training_context"
    return train, names, reason


def _frequency_table(predictions: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for model in MODEL_NAMES:
        col = "p_" + model
        part = predictions.loc[predictions[col].notna()].copy()
        if part.empty:
            continue
        table = part.groupby(["region", "station_id", "month", "diel"], as_index=False).agg(
            n_reports=("y", "size"), n_positive=("y", "sum"),
            observed_frequency=("y", "mean"), predicted_frequency=(col, "mean"),
            raw_frequency_matched=("p_raw_cf", "mean"), n_years=("year", "nunique"))
        table["model"] = model
        table["bias"] = table.predicted_frequency - table.observed_frequency
        table["absolute_error"] = table.bias.abs()
        table["raw_bias_matched"] = table.raw_frequency_matched - table.observed_frequency
        table["raw_absolute_error_matched"] = table.raw_bias_matched.abs()
        rows.append(table)
    columns = ["region", "station_id", "month", "diel", "n_reports", "n_positive",
               "observed_frequency", "predicted_frequency", "raw_frequency_matched",
               "n_years", "model", "bias", "absolute_error", "raw_bias_matched",
               "raw_absolute_error_matched"]
    return pd.concat(rows, ignore_index=True)[columns] if rows else pd.DataFrame(columns=columns)


def _region_balanced(folds: pd.DataFrame, frequencies: pd.DataFrame) -> pd.DataFrame:
    """Equal region weighting; each region first averages its own reports/bins."""
    rows = []
    for model in MODEL_NAMES:
        part = folds.loc[folds.model.eq(model) & folds.status.eq("evaluated")]
        row = {"model": model, "n_evaluated_regions": len(part),
               "n_evaluated_reports": int(part.n_test_supported.sum()),
               "status": "evaluated" if len(part) else "not_evaluated"}
        metrics = list(SCORE_COLUMNS) + ["raw_" + x + "_matched" for x in SCORE_COLUMNS]
        for name in metrics:
            row[name] = float(part[name].mean()) if len(part) else np.nan
        row["n_roc_auc_regions"] = int(part.roc_auc.notna().sum())
        row["n_pr_auc_regions"] = int(part.pr_auc.notna().sum())
        row["brier_improvement_over_raw_matched"] = row["raw_brier_matched"] - row["brier"]
        row["log_loss_improvement_over_raw_matched"] = row["raw_log_loss_matched"] - row["log_loss"]
        f = frequencies.loc[frequencies.model.eq(model)]
        for dest, source in (("station_month_diel_mae", "absolute_error"),
                             ("station_month_diel_bias", "bias"),
                             ("raw_station_month_diel_mae_matched", "raw_absolute_error_matched"),
                             ("raw_station_month_diel_bias_matched", "raw_bias_matched")):
            row[dest] = float(f.groupby("region")[source].mean().mean()) if len(f) else np.nan
        row["n_station_month_diel_bins"] = len(f)
        rows.append(row)
    return pd.DataFrame(rows)


def _pairwise_tables(predictions, config):
    """All model comparisons use the exact intersection of OOF support."""
    rows = []
    for region, data in predictions.groupby("region"):
        for a, b in combinations(MODEL_NAMES, 2):
            part = data.dropna(subset=["p_" + a, "p_" + b])
            if part.empty:
                continue
            row = {"region": region, "model_a": a, "model_b": b,
                   "n_matched": len(part), "n_stations": part.station_id.nunique()}
            sa = _scores(part.y, part["p_" + a], config.probability_clip)
            sb = _scores(part.y, part["p_" + b], config.probability_clip)
            for score in ("brier", "log_loss", "roc_auc", "pr_auc"):
                row[score + "_a"] = sa[score]
                row[score + "_b"] = sb[score]
                row[score + "_b_minus_a"] = sb[score] - sa[score]
            rows.append(row)
    columns = ["region", "model_a", "model_b", "n_matched", "n_stations"]
    columns += [x + s for x in ("brier", "log_loss", "roc_auc", "pr_auc")
                for s in ("_a", "_b", "_b_minus_a")]
    details = pd.DataFrame(rows, columns=columns)
    summary_rows = []
    for (a, b), group in details.groupby(["model_a", "model_b"]):
        row = {"model_a": a, "model_b": b, "n_regions": len(group),
               "n_matched": int(group.n_matched.sum()),
               "n_roc_auc_regions": int(group.roc_auc_b_minus_a.notna().sum()),
               "n_pr_auc_regions": int(group.pr_auc_b_minus_a.notna().sum())}
        row.update({name: float(group[name].mean()) for name in columns[5:]})
        summary_rows.append(row)
    summary_columns = ["model_a", "model_b", "n_regions", "n_matched",
                       "n_roc_auc_regions", "n_pr_auc_regions"] + columns[5:]
    return details, pd.DataFrame(summary_rows, columns=summary_columns)


def _coverage_table(prepared, predictions):
    data = prepared.copy()
    data["_known"] = data.y.notna().astype(int)
    data["_unknown"] = data.y.isna().astype(int)
    for name in ("logistic_cf", "logistic_height", "logistic_terrain"):
        predicted = predictions.set_index("row_id")["p_" + name].notna()
        data["_predicted_" + name] = data.row_id.map(predicted).fillna(False).astype(int)
    result = data.groupby(["region", "station_id", "year", "month", "diel"],
                          as_index=False, dropna=False).agg(
        n_input=("row_id", "size"), n_known_labels=("_known", "sum"),
        n_unknown_labels=("_unknown", "sum"), n_core_eligible=("core_eligible", "sum"),
        n_predicted_cf=("_predicted_logistic_cf", "sum"),
        n_predicted_height=("_predicted_logistic_height", "sum"),
        n_predicted_terrain=("_predicted_logistic_terrain", "sum"))
    result["unknown_label_fraction"] = result.n_unknown_labels / result.n_input
    result["eligible_input_fraction"] = result.n_core_eligible / result.n_input
    return result


def calibrate_panel(panel: pd.DataFrame, *, config: CalibrationConfig | None = None) -> CalibrationResult:
    """Fit fixed candidates with every region held out in turn.

    Each learned probability in ``predictions`` is exclusively out-of-region.
    Fixed baselines use the corresponding measured feature without fitting.
    Missing predictor support and inadequate training labels yield NaN, never a
    substitute fitted-on-all prediction. Metrics include a raw-CF comparator on
    the same rows; pairwise tables also match support between calibrated models.
    """
    config = config or CalibrationConfig()
    source_columns = set(panel.columns)
    prepared, data = _prepare_panel(panel)
    features = _engineer_features(data, config.probability_clip)
    predictions = data.copy()
    predictions["held_out_region"] = predictions.region
    for name in MODEL_NAMES:
        predictions["p_" + name] = np.nan
    for name in FIXED_BASELINES:
        values = _numeric(data, name)
        predictions["p_" + name] = values.where(values.between(0, 1))
    fold_rows = []
    regions = sorted(data.region.unique())
    for region in regions:
        train_pool = data.loc[data.region.ne(region)]
        test_pool = data.loc[data.region.eq(region)]
        for model_name in MODEL_NAMES:
            spec = next((x for x in MODEL_SPECS if x.name == model_name), None)
            if spec is None:
                train, names, reason = train_pool, (), ""
                supported = predictions.loc[test_pool.index, "p_" + model_name].notna()
                test = test_pool.loc[supported]
                if model_name not in source_columns:
                    reason = "missing_columns:" + model_name
                elif test.empty:
                    reason = "no_test_predictor_support"
            else:
                train, names, reason = _training_support(
                    train_pool, features, spec, config, source_columns)
                test = test_pool.loc[_complete(features.loc[test_pool.index], names + spec.support_features)]
                if not reason and len(test) == 0:
                    reason = "no_test_predictor_support"
            row = {
                "region": region, "model": model_name,
                "n_train": len(train), "n_train_positive": int(train.y.sum()),
                "n_train_negative": int(len(train) - train.y.sum()),
                "n_train_regions": int(train.region.nunique()),
                "n_train_stations": int(train.station_id.nunique()),
                "n_test": len(test_pool), "n_test_supported": len(test),
                "n_test_positive": int(test.y.sum()),
                "n_test_negative": int(len(test) - test.y.sum()),
                "n_test_stations": int(test.station_id.nunique()),
                "features_json": json.dumps(list(names)),
                "training_regions_json": json.dumps(sorted(train.region.unique())),
                "status": "skipped", "skip_reason": reason,
            }
            row.update({x: np.nan for x in SCORE_COLUMNS})
            row.update({"raw_" + x + "_matched": np.nan for x in SCORE_COLUMNS})
            if not reason:
                try:
                    if spec is not None:
                        fitted = _fit_model(model_name, names, features, train, config)
                        predictions.loc[test.index, "p_" + model_name] = fitted.pipeline.predict_proba(
                            features.loc[test.index, list(names)])[:, 1]
                    p = predictions.loc[test.index, "p_" + model_name]
                    row.update(_scores(test.y, p, config.probability_clip))
                    raw_scores = _scores(test.y, test.raw_cf, config.probability_clip)
                    row.update({"raw_" + x + "_matched": v for x, v in raw_scores.items()})
                    row["status"] = "evaluated"
                except ConvergenceWarning:
                    row["skip_reason"] = "logistic_did_not_converge"
            fold_rows.append(row)
    count_cols = ["n_train", "n_train_positive", "n_train_negative", "n_train_regions",
                  "n_train_stations", "n_test", "n_test_supported", "n_test_positive",
                  "n_test_negative", "n_test_stations"]
    fold_columns = ["region", "model"] + count_cols + ["features_json", "training_regions_json",
                    "status", "skip_reason"] + list(SCORE_COLUMNS)
    fold_columns += ["raw_" + x + "_matched" for x in SCORE_COLUMNS]
    folds = pd.DataFrame(fold_rows, columns=fold_columns)
    frequencies = _frequency_table(predictions)
    balanced = _region_balanced(folds, frequencies)
    pairs, pair_summary = _pairwise_tables(predictions, config)
    coverage = _coverage_table(prepared, predictions)
    final_models, final_notes = {}, {}
    for spec in MODEL_SPECS:
        evaluated = folds.loc[folds.model.eq(spec.name) & folds.status.eq("evaluated")]
        train, names, reason = _training_support(data, features, spec, config, source_columns)
        n_same_features = int(evaluated.features_json.eq(json.dumps(list(names))).sum())
        if spec.evaluation_only:
            reason = "evaluation_only_control"
        elif not config.fit_final:
            reason = "final_refit_disabled"
        elif not reason and len(evaluated) < config.min_final_evaluated_regions:
            reason = "insufficient_evaluated_regions_for_final_refit"
        elif not reason and n_same_features < config.min_final_evaluated_regions:
            reason = "final_feature_schema_insufficiently_evaluated"
        note = {
            "status": "skipped", "skip_reason": reason, "n_train": len(train),
            "n_train_positive": int(train.y.sum()),
            "n_train_negative": int(len(train) - train.y.sum()),
            "n_evaluated_regions": len(evaluated),
            "n_evaluated_regions_with_final_features": n_same_features,
            "features": list(names),
            "support_features": list(spec.support_features),
            "fit_scope": "All eligible labeled rows after outer CV; not validation predictions",
        }
        if not reason:
            try:
                fitted = _fit_model(spec.name, names, features, train, config)
                note["status"] = "fitted_after_evaluation"
                fitted.metadata = note.copy()
                final_models[spec.name] = fitted
            except ConvergenceWarning:
                note["skip_reason"] = "logistic_did_not_converge"
        final_notes[spec.name] = note
    learned_names = {spec.name for spec in MODEL_SPECS}
    n_learned_folds = int((folds.model.isin(learned_names) & folds.status.eq("evaluated")).sum())
    metadata = {
        "schema_version": SCHEMA_VERSION,
        "status": "provisional_calibration_pilot" if n_learned_folds else "insufficient_calibration_support",
        "release_ready": False,
        "evaluation_target": EVALUATION_TARGET,
        "validation_source": "held_out_region_only",
        "outer_folds": "leave_one_region_out; all stations in a region withheld together",
        "predictor_preprocessing": "fixed transforms; scaler and context availability fitted in training folds only",
        "temporal_context": "UTC nominal slot for year/month/daylight; actual report time retained; time used when slot is absent",
        "model_selection": "none; fixed candidates, no tuning on outer labels, all qualifying models refitted",
        "class_weighting": "none; rebalancing the outcome would change probability calibration",
        "row_weighting": "one row per station and nominal slot; no correction for unobserved reporting times",
        "config": asdict(config),
        "n_input": len(prepared), "n_known_labels": int(prepared.y.notna().sum()),
        "n_unknown_labels": int(prepared.y.isna().sum()), "n_core_eligible": len(data),
        "n_stations": int(data.station_id.nunique()), "n_regions": len(regions),
        "regions": regions, "years": sorted(int(x) for x in data.year.dropna().unique()),
        "n_learned_evaluated_folds": n_learned_folds,
        "excluded_row_counts": prepared.loc[~prepared.core_eligible, "exclusion_reason"].value_counts().to_dict(),
        "label_reason_counts": prepared.label_reason.value_counts().to_dict(),
        "candidate_models": list(MODEL_NAMES),
        "terrain_increment_control": {
            "model": "logistic_height_terrain_support", "comparison": "logistic_terrain",
            "support": "identical complete-case training and test rows, with training-only context availability",
            "fit_inputs": "CF, height and supported temporal context; winds and slope only determine support",
            "final_refit": "disabled; evaluation-only control",
        },
        "fixed_baselines": {
            name: {"source_column": name, "source_column_present": name in source_columns,
                   "n_supported_rows": int(predictions["p_" + name].notna().sum()),
                   "fitted": False, "missing_values": "unsupported; no substitutions"}
            for name in FIXED_BASELINES
        },
        "final_models": final_notes,
        "metrics": {
            "probability_units": "0..1; multiply frequency differences by 100 for percentage points",
            "pr_auc": "average precision; undefined when the evaluation labels have one class",
            "log_loss": "natural logarithms with the prespecified probability clip",
            "region_balanced": "arithmetic mean of region-specific scores; each region receives equal weight",
            "frequency": "station-month-diel averages over matched ascertainable reports, pooled over input years",
            "comparison": "raw scores matched to each model; all model contrasts use pairwise intersection of OOF rows",
            "pairwise_sign": "b_minus_a; negative Brier/log-loss differences favor model_b",
        },
        "terrain_covariates_evaluated": bool(((folds.model == "logistic_terrain") & folds.status.eq("evaluated")).any()),
        "fine_scale_gain_established": False,
        "warnings": [
            "Observed-label prevalence is conditional on ascertainment; unknown and absent reports may be nonrandom.",
            "Coverage denominators count input rows only; missing station-slot records outside the panel are not counted.",
            "Two sampled years or incomplete calendars do not validate 1991--2020 normals or trends.",
            "Regional transfer and terrain covariates do not establish 90 m effective resolution; paired local validation is separate.",
            "Event metrics treat reports as score contributions, not independent replicates; no IID uncertainty intervals are reported.",
            "Model-level comparisons with different support must use the pairwise matched tables, not unmatched summary rankings.",
            "Final fitted models are development artifacts; no final-fit predictions are included in validation files.",
        ],
    }
    return CalibrationResult(predictions, folds, frequencies, balanced, pairs, pair_summary,
                             coverage, metadata, final_models)


def _json_safe(value):
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if isinstance(value, (np.integer, np.floating, np.bool_)):
        value = value.item()
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def write_calibration(result: CalibrationResult, out_dir) -> None:
    """Write audit tables and a separately marked final-model bundle."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    tables = {
        "oof_predictions.csv": result.predictions,
        "fold_metrics.csv": result.fold_metrics,
        "station_month_diel_frequency.csv": result.frequency_metrics,
        "region_balanced_metrics.csv": result.region_balanced_metrics,
        "pairwise_fold_metrics.csv": result.pairwise_metrics,
        "pairwise_region_balanced_metrics.csv": result.pairwise_region_balanced_metrics,
        "observation_coverage.csv": result.coverage,
    }
    for filename, frame in tables.items():
        frame.to_csv(out / filename, index=False)
    model_path = out / "final_models.joblib"
    if result.final_models:
        temporary = out / "final_models.joblib.tmp"
        joblib.dump({"schema_version": SCHEMA_VERSION,
                     "fit_scope": "final_refits_after_held_out_region_evaluation",
                     "models": result.final_models,
                     "config": result.metadata["config"],
                     "release_ready": False}, temporary)
        temporary.replace(model_path)
    else:
        # Reusing an output directory must not expose an older successful fit.
        model_path.unlink(missing_ok=True)
    summary = dict(result.metadata)
    summary["region_balanced_metrics"] = result.region_balanced_metrics.to_dict(orient="records")
    summary["pairwise_region_balanced_metrics"] = result.pairwise_region_balanced_metrics.to_dict(orient="records")
    summary["serialized_models"] = list(result.final_models)
    summary["model_artifact"] = model_path.name if result.final_models else None
    (out / "summary.json").write_text(json.dumps(_json_safe(summary), indent=2, allow_nan=False) + "\n",
                                      encoding="utf-8")
