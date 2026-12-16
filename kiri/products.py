"""Named terrain-relative products from scheduled, interval-supported inputs.

This module packages existing exposure arithmetic; it does not fit, calibrate,
or validate a fog model. Geometric contact scores retain score names throughout.
Time gaps are unresolved, and missingness bounds are not confidence intervals.
"""
from copy import deepcopy
from datetime import datetime, timezone
import json

import numpy as np

from .field import ExposureAccumulator


SCHEMA_VERSION = "1.0.0"
QUANTITIES = {
    "liquid_immersion_probability": "屋外で液体雲に包まれる確率",
    "visibility_fog_probability": "視程基準の霧確率",
    "geometric_contact_score": "雲層形状に基づく接触スコア",
}


def parse_utc(value):
    """Read an explicit timezone, normalizing offsets to UTC."""
    if not isinstance(value, str):
        raise ValueError("timestamps must be ISO strings with a timezone")
    try:
        date = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as exc:
        raise ValueError("invalid ISO timestamp") from exc
    if date.tzinfo is None or date.utcoffset() is None:
        raise ValueError("timestamps require an explicit timezone")
    return date.astimezone(timezone.utc)


def _utc_string(date):
    return date.isoformat().replace("+00:00", "Z")


def validate_metadata(metadata):
    """Require the meaning, temporal support, height reference and provenance.

    A calibration reference is a declared upstream source, not a certification
    by this exporter. Both accepted statuses are explicitly non-release states.
    """
    if not isinstance(metadata, dict):
        raise ValueError("metadata must be an object")
    required = {
        "quantity_kind", "target_definition", "terrain_kind", "height_reference",
        "height_m", "vertical_datum", "terrain_source", "native_support",
        "model_version", "validation_scope", "input_time_support",
        "period_start", "period_end", "status",
    }
    if required - metadata.keys():
        raise ValueError("missing metadata: " + ", ".join(sorted(required - metadata.keys())))
    result = deepcopy(metadata)
    for name in required - {"height_m"}:
        if not isinstance(result[name], str) or not result[name].strip():
            raise ValueError("nonempty string required: " + name)
    if result["quantity_kind"] not in QUANTITIES:
        raise ValueError("unknown quantity_kind")
    if result["status"] not in {"research_prototype", "synthetic_demo"}:
        raise ValueError("this exporter supports research prototypes and synthetic demos only")
    if result["input_time_support"] != "interval_mean":
        raise ValueError("interval_mean required; snapshots cannot be converted to exposure hours")
    references = {"bare_earth_dem": "above_bare_earth", "dsm": "above_dsm"}
    if references.get(result["terrain_kind"]) != result["height_reference"]:
        raise ValueError("terrain_kind and height_reference must agree; DSM is not bare earth")
    height = result["height_m"]
    if isinstance(height, (str, bool)) or not np.isscalar(height):
        raise ValueError("height_m must be a finite nonnegative number")
    try:
        height = float(height)
    except (TypeError, ValueError) as exc:
        raise ValueError("height_m must be a finite nonnegative number") from exc
    if not np.isfinite(height) or height < 0:
        raise ValueError("height_m must be a finite nonnegative number")
    result["height_m"] = height
    if result["quantity_kind"] != "geometric_contact_score":
        reference = result.get("calibration_reference")
        if not isinstance(reference, str) or not reference.strip():
            raise ValueError("probability products require a declared calibration_reference")
    start, end = parse_utc(result["period_start"]), parse_utc(result["period_end"])
    if end <= start:
        raise ValueError("period_end must follow period_start")
    result["period_start"], result["period_end"] = _utc_string(start), _utc_string(end)
    try:
        json.dumps(result, allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise ValueError("metadata must contain finite JSON values") from exc
    return result


def _indicator(name, unit, label, description, **extra):
    return dict(id=name, unit=unit, display_name_ja=label,
                description=description, **extra)


def indicator_catalog(quantity_kind):
    """The unit '1' means a fraction; percentage display multiplies it by 100."""
    if quantity_kind not in QUANTITIES:
        raise ValueError("unknown quantity_kind")
    score = quantity_kind == "geometric_contact_score"
    noun = "接触スコア" if score else (
        "雲への曝露" if quantity_kind == "liquid_immersion_probability" else "霧")
    mean_id = "mean_contact_score_resolved" if score else "frequency_conditional"
    integral_id = "contact_score_integral_resolved_h" if score else "expected_contact_hours_resolved"
    low_h = "contact_score_integral_lower_h" if score else "lower_expected_contact_hours"
    high_h = "contact_score_integral_upper_h" if score else "upper_expected_contact_hours"
    low_f = "lower_mean_contact_score" if score else "lower_frequency"
    high_f = "upper_mean_contact_score" if score else "upper_frequency"
    bound = dict(uncertainty_kind="missing_intervals_only_not_confidence_interval")
    return [
        _indicator(mean_id, "1", noun + ("の時間加重平均" if score else "の時間割合"),
                   "Duration-weighted mean over resolved intervals only; not event count."),
        _indicator(integral_id, "score h" if score else "h",
                   noun + ("の時間積分" if score else "の期待総時間（評価済み区間）"),
                   "Sum of input value times interval hours over resolved intervals. "
                   + ("A score integral, not physical fog duration." if score else
                      "Expected occupation time, not the duration of one continuous event.")),
        _indicator("valid_hours", "h", "評価できた時間", "Total duration with finite input and resolved source."),
        _indicator("scheduled_hours", "h", "対象期間の時間", "Entire requested period, including omitted intervals."),
        _indicator("missing_hours", "h", "評価できなかった時間", "Scheduled hours minus valid hours; unknown is not clear."),
        _indicator("coverage", "1", "時間の被覆率", "Valid hours divided by scheduled hours; not model skill."),
        _indicator("weather_only_share_of_resolved", "1", "気象モデルのみで推定した時間割合",
                   "Weather-only hours divided by valid hours; undefined if all hours are missing."),
        _indicator("fused_share_of_resolved", "1", "融合推定による時間割合",
                   "Fused-input hours divided by valid hours; undefined if all hours are missing."),
        _indicator(low_h, "score h" if score else "h", noun + "の時間積分下限",
                   "Resolved integral plus zero contribution from unknown intervals.", **bound),
        _indicator(high_h, "score h" if score else "h", noun + "の時間積分上限",
                   "Resolved integral plus the full duration of unknown intervals.", **bound),
        _indicator(low_f, "1", noun + "の全期間平均下限",
                   "Lower integral divided by all scheduled hours.", **bound),
        _indicator(high_f, "1", noun + "の全期間平均上限",
                   "Upper integral divided by all scheduled hours.", **bound),
    ]


class ProductAccumulator:
    """Stream one period and one terrain-relative target height on a 2-D grid.

    Use a separate instance/output directory for each height and period. The
    upstream model supplies interval-mean probabilities (or explicitly named
    bounded geometry scores), never intermittent samples with invented support.
    """

    def __init__(self, shape, metadata, domain_mask=None):
        if (not isinstance(shape, (tuple, list)) or len(shape) != 2
                or any(isinstance(n, bool) or not isinstance(n, (int, np.integer)) or n < 1 for n in shape)):
            raise ValueError("a nonempty two-dimensional shape is required")
        self.shape = tuple(int(n) for n in shape)
        self.metadata = validate_metadata(metadata)
        self.start = parse_utc(self.metadata["period_start"])
        self.end = parse_utc(self.metadata["period_end"])
        self.period_hours = (self.end - self.start).total_seconds() / 3600
        if domain_mask is None:
            domain_mask = np.ones(self.shape, dtype=bool)
        if np.ma.isMaskedArray(domain_mask):
            raise ValueError("masked arrays require explicit boolean domain_mask values")
        self.domain_mask = np.asarray(domain_mask)
        if self.domain_mask.dtype != bool or self.domain_mask.shape != self.shape:
            raise ValueError("domain_mask must be boolean with the product shape")
        self.domain_mask = self.domain_mask.copy()
        self.accumulator = ExposureAccumulator(self.shape)
        self.cursor = self.start
        self.input_intervals = 0
        self.inserted_gaps = 0
        self._result = None

    def _hours(self, date):
        return (date - self.start).total_seconds() / 3600

    def _missing_until(self, end):
        if end > self.cursor:
            self.accumulator.update(np.full(self.shape, np.nan),
                                    np.full(self.shape, "unresolved"),
                                    self._hours(self.cursor), self._hours(end))
            self.cursor = end
            self.inserted_gaps += 1

    def update(self, probability, source, start_utc, end_utc, *, posterior_resolved_mass=None):
        """Add a supported interval; insert intervening gaps as unresolved.

        Invalid inputs are rejected before any accumulated state is changed.
        Overlaps/out-of-order intervals and out-of-period intervals are errors.
        Conditional values from query_liquid must carry their resolved_mass.
        Partial posterior support cannot be promoted to a fully supported time
        interval: supply NaN/unresolved until its bounds are handled upstream.
        """
        if self._result is not None:
            raise ValueError("product already finished")
        start, end = parse_utc(start_utc), parse_utc(end_utc)
        if start < self.start or end > self.end or end <= start:
            raise ValueError("invalid interval or interval outside requested period")
        if start < self.cursor:
            raise ValueError("overlapping or out-of-order intervals")
        if any(np.ma.isMaskedArray(value) for value in (probability, source, posterior_resolved_mass)):
            raise ValueError("masked arrays must be converted explicitly to NaN/unresolved inputs")
        p, s = np.asarray(probability, dtype=float), np.asarray(source)
        if p.shape != self.shape or s.shape != self.shape:
            raise ValueError("input arrays must match the product shape")
        valid = np.isfinite(p)
        if np.any(np.isinf(p) | (valid & ((p < 0) | (p > 1)))):
            raise ValueError("finite values must lie in [0,1]; missing uses NaN")
        if not np.isin(s, ["fused", "weather_only", "unresolved"]).all():
            raise ValueError("unknown source")
        if np.any(valid != (s != "unresolved")):
            raise ValueError("source must agree with finite input support")
        if posterior_resolved_mass is not None:
            mass = np.asarray(posterior_resolved_mass, dtype=float)
            if mass.shape != self.shape:
                raise ValueError("posterior_resolved_mass must match the product shape")
            if np.any(np.isinf(mass) | (np.isfinite(mass) & ((mass < 0) | (mass > 1)))):
                raise ValueError("invalid posterior_resolved_mass")
            if np.any(valid & (~np.isfinite(mass) | ~np.isclose(mass, 1, rtol=0, atol=1e-12))):
                raise ValueError("partial posterior support: conditional probabilities need separate bounds; use NaN/unresolved")
        self._missing_until(start)
        self.accumulator.update(p, s, self._hours(start), self._hours(end))
        self.cursor = end
        self.input_intervals += 1

    def finish(self):
        """Return named arrays and a JSON-safe catalog, preserving unknown cells."""
        if self._result is not None:
            return self._result
        self._missing_until(self.end)
        layers = self.accumulator.finish()
        layers["missing_hours"] = layers["scheduled_hours"] - layers["valid_hours"]
        layers["lower_expected_contact_hours"] = layers["expected_contact_hours_resolved"].copy()
        layers["upper_expected_contact_hours"] = layers["expected_contact_hours_resolved"] + layers["missing_hours"]
        if self.metadata["quantity_kind"] == "geometric_contact_score":
            # Reuse bounded weighted-average arithmetic, retaining diagnostic
            # names so its numerical outputs cannot be mistaken for fog hours.
            renames = {
                "frequency_conditional": "mean_contact_score_resolved",
                "expected_contact_hours_resolved": "contact_score_integral_resolved_h",
                "lower_expected_contact_hours": "contact_score_integral_lower_h",
                "upper_expected_contact_hours": "contact_score_integral_upper_h",
                "lower_frequency": "lower_mean_contact_score",
                "upper_frequency": "upper_mean_contact_score",
            }
            layers = {renames.get(name, name): value for name, value in layers.items()}
        layers = {name: np.where(self.domain_mask, value, np.nan) for name, value in layers.items()}
        catalog = indicator_catalog(self.metadata["quantity_kind"])
        if set(layers) != {item["id"] for item in catalog}:
            raise RuntimeError("indicator catalog does not match product arrays")
        manifest = {
            "schema_version": SCHEMA_VERSION,
            "metadata": deepcopy(self.metadata),
            "quantity_display_name_ja": QUANTITIES[self.metadata["quantity_kind"]],
            "shape": list(self.shape),
            "input_intervals": self.input_intervals,
            "inserted_unresolved_intervals": self.inserted_gaps,
            "period_hours": self.period_hours,
            "indicators": catalog,
            "bounds_interpretation": "Unknown-interval bounds conditional on supplied values; not calibration or confidence intervals.",
            "calibration_interpretation": "The calibration reference is declared upstream provenance; this exporter does not calibrate or verify predictive skill.",
            "posterior_support_interpretation": "Inputs represent fully resolved marginal values; conditional values with partial posterior support cannot enter as resolved intervals.",
            "height_interpretation": "Outdoor ambient estimate at the stated offset above the named terrain surface; no canopy-interior or understory transfer.",
            "spatial_interpretation": "Output pixel spacing is not independent observational resolution; native_support remains authoritative.",
            "not_computed": {
                "event_count": "Requires a jointly supported time sequence; marginal values alone do not identify event count.",
                "continuous_duration": "Requires temporal dependence and onset/cessation validation; an integral is not one event's duration.",
                "visibility_m": "Requires an independently validated visibility model.",
                "lwc_g_m3": "Requires separately supported liquid-water measurements or retrieval.",
                "lwp_g_m2": "Requires separately supported column liquid-water retrieval; not local liquid content.",
                "deposition_mm": "Requires liquid-water, wind, collection and surface validation.",
                "vertical_volume": "These are terrain-relative 2-D summaries; a draped map is not a 3-D fog retrieval.",
            },
        }
        self._result = {"layers": layers, "manifest": manifest}
        return self._result
