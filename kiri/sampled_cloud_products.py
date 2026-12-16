"""Name and export the MCI pilot's sampled model-cloud diagnostics honestly.

The input is an already aggregated 19-band MCI raster.  It contains sparse
instantaneous ERA5 samples, not interval probabilities, so this adapter never
uses ``ProductAccumulator`` or converts fractions into exposure hours.
"""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
import re

import numpy as np

from kiri.product_export import validate_grid


SOURCE_BANDS = ("cif_annual", *(f"cif_{month:02d}" for month in range(1, 13)),
                "cif_day", "cif_night", "cif_dry", "below_model_share",
                "kapos_class", "dsm_m")
FRACTION_TOLERANCE = 1e-6
_MONTH_DAYS = (31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31)


def _json_copy(value, name):
    if not isinstance(value, dict):
        raise ValueError(name + " must be an object")
    try:
        json.dumps(value, allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise ValueError(name + " must be finite JSON-safe data") from exc
    return copy.deepcopy(value)


def _integer(value):
    return isinstance(value, int) and not isinstance(value, bool)


def _validate_audit(sampling_audit):
    audit = _json_copy(sampling_audit, "sampling_audit")
    if audit.get("schema_version") != "kiri.mci_sampling_audit.v1":
        raise ValueError("unsupported sampling audit schema_version")
    if audit.get("status") != "passed":
        raise ValueError("sampling audit status must be passed")
    period = audit.get("source_period")
    if not isinstance(period, dict):
        raise ValueError("sampling audit needs source_period")
    start, end = period.get("start_year"), period.get("end_year")
    if not (_integer(start) and _integer(end) and 1 <= start <= end <= 9998):
        raise ValueError("source_period must contain ordered integer years")
    years = list(range(start, end + 1))
    months = audit.get("months")
    if not isinstance(months, list) or len(months) != 12:
        raise ValueError("sampling audit must contain all 12 months")
    seen = set()
    expected = len(years) * 4 * 8
    for month in months:
        if not isinstance(month, dict):
            raise ValueError("sampling audit month must be an object")
        number = month.get("month")
        if not _integer(number) or number not in range(1, 13) or number in seen:
            raise ValueError("sampling audit months must be unique integers 1..12")
        seen.add(number)
        covered = month.get("years_covered")
        if (not isinstance(covered, list) or any(not _integer(y) for y in covered)
                or sorted(covered) != years):
            raise ValueError("every month must cover exactly source_period years")
        for key in ("planned", "attempted", "successful"):
            if not _integer(month.get(key)) or month[key] != expected:
                raise ValueError("every month needs the complete 4-day, 8-time sampling plan: " + key)
    if "time_support" in audit and audit["time_support"] != "scheduled_snapshot_samples":
        raise ValueError("sampling audit time_support must be scheduled_snapshot_samples")
    total = audit.get("total")
    if total is not None:
        if not isinstance(total, dict):
            raise ValueError("sampling audit total must be an object")
        for key in ("planned", "attempted", "successful"):
            if key in total and (not _integer(total[key]) or total[key] != 12 * expected):
                raise ValueError("sampling audit total disagrees with months: " + key)
    return audit, start, end, 12 * expected


def _validate_provenance(provenance):
    result = _json_copy(provenance, "provenance")
    for key in ("source_run_id", "source_artifact_id"):
        value = result.get(key)
        if not ((_integer(value) and value > 0)
                or (isinstance(value, str) and value.isdigit() and int(value) > 0)):
            raise ValueError("provenance needs a positive " + key)
    for key in ("source_commit", "source_artifact_name"):
        if not isinstance(result.get(key), str) or not result[key].strip():
            raise ValueError("provenance needs nonempty " + key)
    if not re.fullmatch(r"[a-fA-F0-9]{40}", result["source_commit"]):
        raise ValueError("source_commit must be a full 40-character commit SHA")
    for key in ("source_artifact_sha256", "replay_audit_sha256"):
        if key in result and (not isinstance(result[key], str)
                              or not re.fullmatch(r"[a-fA-F0-9]{64}", result[key])):
            raise ValueError(key + " must be a SHA256 digest")
    return result


def _sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _indicator(metric_id, japanese, description, source_bands, *, unit="1", **extra):
    return {"id": metric_id, "unit": unit, "display_name_ja": japanese,
            "description": description, "source_bands": source_bands, **extra}


def build_sampled_cloud_product(source_tif: Path, sampling_audit: dict, provenance: dict):
    """Return ``(product, grid)`` for ``product_export.export_product``.

    This verifies the agreed audit schema and native raster contents.  The
    supplied audit is retained; running the upstream ledger/NPZ audit or a
    raster replay is a separate operation.  No files are written here.
    """
    audit, start_year, end_year, sample_count = _validate_audit(sampling_audit)
    provenance = _validate_provenance(provenance)
    try:
        import rasterio
    except ImportError as exc:
        raise ImportError("sampled cloud products require rasterio") from exc

    source_tif = Path(source_tif)
    with rasterio.open(source_tif) as dataset:
        if (dataset.count != len(SOURCE_BANDS)
                or len(set(dataset.descriptions)) != len(SOURCE_BANDS)
                or set(dataset.descriptions) != set(SOURCE_BANDS)):
            raise ValueError("source must have exactly the 19 named MCI pilot bands")
        grid = validate_grid({"shape": list(dataset.shape),
                              "crs": dataset.crs.to_string() if dataset.crs else None,
                              "transform": list(dataset.transform)[:6]})
        source_tags = dataset.tags()
        source_descriptions = list(dataset.descriptions)
        raw = {}
        # Native reads are essential: the original raster's averaged overviews
        # would turn Kapos class codes into meaningless fractional categories.
        for index, name in enumerate(dataset.descriptions, start=1):
            masked = dataset.read(index, masked=True)
            values = np.asarray(masked.data, dtype=float).copy()
            values[np.ma.getmaskarray(masked)] = np.nan
            if np.isinf(values).any():
                raise ValueError("infinite source values in " + name)
            raw[name] = values

    domain = np.isfinite(raw["dsm_m"])
    if not domain.any():
        raise ValueError("source has no finite DSM domain")
    for values in raw.values():
        values[~domain] = np.nan
    excursions = {}
    for name in SOURCE_BANDS[:17]:
        values = raw[name]
        finite = values[np.isfinite(values)]
        if ((finite < -FRACTION_TOLERANCE) | (finite > 1 + FRACTION_TOLERANCE)).any():
            raise ValueError("fraction outside [0,1] tolerance in " + name)
        count = int(np.count_nonzero((finite < 0) | (finite > 1)))
        if count:
            excursions[name] = count
    classes = raw["kapos_class"][np.isfinite(raw["kapos_class"])]
    if ((classes < 0) | (classes > 6) | (classes != np.floor(classes))).any():
        raise ValueError("mountain class must be an integer Kapos code 0..6")

    layers, indicators = {}, []

    def add(source, metric_id, japanese, description, **extra):
        layers[metric_id] = raw[source]
        indicators.append(_indicator(metric_id, japanese, description, [source], **extra))

    add("cif_annual", "annual_model_cloud_fraction", "年間平均のモデル雲量",
        "Calendar-weighted mean of twelve monthly sampled total model cloud fractions at DSM + 0 m; "
        "non-leap month-day weights, not observed immersion frequency or continuous exposure.")
    for month in range(1, 13):
        add(f"cif_{month:02d}", f"monthly_model_cloud_fraction_{month:02d}",
            f"{month}月の平均モデル雲量",
            "Mean total ERA5 model cloud fraction across scheduled instantaneous samples in this "
            "calendar month, evaluated at DSM + 0 m; day and night samples pooled.", month=month)
    add("cif_day", "day_model_cloud_fraction", "昼の平均モデル雲量",
        "Calendar-weighted mean of monthly daytime sampled total model cloud fractions; "
        "upstream solar-day classification, not all daytime hours.")
    add("cif_night", "night_model_cloud_fraction", "夜の平均モデル雲量",
        "Calendar-weighted mean of monthly nighttime sampled total model cloud fractions; "
        "upstream solar-night classification, not all nighttime hours.")
    add("cif_dry", "dry_weighted_model_cloud_fraction", "無降水条件で重み付けしたモデル雲量",
        "Calendar-weighted mean of cloud fraction multiplied by the indicator precipitation < 0.1 mm/h. "
        "The denominator includes all valid samples, not only dry samples; this is not water deposition.")
    add("below_model_share", "lowest_level_substitution_share", "最下層の雲量で代用した割合",
        "Calendar-weighted below-lowest-model-level substitution share after interpolation on the 50 m "
        "height grid and combination of four native columns; diagnostic, not observed spatial coverage.")
    add("kapos_class", "mountain_class", "山岳区分（Kapos）",
        "Kapos mountain class 1..6; code 0 is non-mountain land. Outside the finite DSM domain is NaN. "
        "Source uses 30 arcsec slope and 7 km range, with tile-edge limitations.",
        category_codes={"0": "non_mountain_land", **{str(k): f"Kapos_{k}" for k in range(1, 7)}})
    add("dsm_m", "dsm_height_m", "DSM の標高",
        "Copernicus GLO-90 digital surface model height in metres; ERA5/DSM vertical datum alignment "
        "is unverified. This is not bare-earth elevation.", unit="m")

    difference_id = "night_minus_day_model_cloud_fraction"
    layers[difference_id] = raw["cif_night"] - raw["cif_day"]
    indicators.append(_indicator(difference_id, "夜と昼のモデル雲量の差",
        "Night mean minus day mean in fraction units; positive values indicate more modeled cloud "
        "at the sampled nighttime conditions. Both source means are required.", ["cif_night", "cif_day"]))
    range_id = "monthly_range_model_cloud_fraction"
    monthly = np.stack([raw[f"cif_{month:02d}"] for month in range(1, 13)])
    layers[range_id] = monthly.max(axis=0) - monthly.min(axis=0)
    indicators.append(_indicator(range_id, "月別モデル雲量の最大差",
        "Maximum minus minimum of the twelve monthly model cloud fractions; all twelve months "
        "must be finite. This describes seasonal contrast, not event variability.", list(SOURCE_BANDS[1:13])))

    metadata = {
        "status": "research_prototype",
        "quantity_kind": "model_cloud_fraction_diagnostic",
        "target_definition": "ERA5 total model cloud fraction sampled at DSM + 0 m",
        "input_time_support": "sampled_instants",
        "terrain_kind": "dsm", "height_reference": "above_dsm", "height_m": 0.0,
        "vertical_datum": "unverified ERA5 geopotential-height / Copernicus GLO-90 DSM alignment",
        "terrain_source": "Copernicus DEM GLO-90 DSM; ESA WorldCover 2021 land mask",
        "native_support": "ERA5 native 0.25 degree columns, model levels 88..137; 50 m vertical grid "
                          "and four-corner spatial interpolation; output spacing is not observation resolution",
        "model_version": "KIRI-MCI v1 pilot @ " + provenance["source_commit"],
        "validation_scope": "Sampling audit checks schedule and accumulator counts; adapter checks "
                            "raster schema and ranges. Raster replay references, if supplied, are retained "
                            "in provenance. Predictive accuracy is unvalidated.",
        "calibration_reference": "none; raw model diagnostic without empirical fog calibration",
        "source_period": {"start_year": start_year, "end_year": end_year},
        "period_start": f"{start_year:04d}-01-01T00:00:00Z",
        "period_end": f"{end_year + 1:04d}-01-01T00:00:00Z",
        "scheduled_sample_count": sample_count, "successful_sample_count": sample_count,
        "sampling_audit_status": audit["status"],
        "source_tif_name": source_tif.name, "source_tif_sha256": _sha256(source_tif),
        "provenance": provenance,
        "spatial_support_status": "not encoded in the source raster; see any separate replay audit",
        "fraction_rounding_tolerance": FRACTION_TOLERANCE,
        "fraction_rounding_excursions_preserved": excursions,
        "annual_month_day_weights": list(_MONTH_DAYS),
    }
    manifest = {
        "schema_version": "kiri.sampled_cloud_product.v1", "metadata": metadata,
        "indicators": indicators, "sampling_audit": audit,
        "source": {"filename": source_tif.name, "band_descriptions": source_descriptions,
                   "original_tags": source_tags, "provenance": provenance},
        "quantity_interpretation": "Total model cloud fraction can include ice. It is not calibrated "
            "liquid immersion probability, visibility-defined fog probability, liquid water amount, or deposition.",
        "sampling_interpretation": "Four rotating days per month at 00,03,06,09,12,15,18,21 UTC. "
            "Samples are instantaneous; the source period is a sampling envelope, not continuous coverage. "
            "Duration, event frequency and exposure hours cannot be recovered from these aggregates.",
        "annual_interpretation": "Twelve monthly means are weighted by non-leap calendar month days / 365. "
            "Day/night products first condition each monthly mean on the upstream solar classification.",
        "dry_interpretation": "Cloud fraction times the precipitation < 0.1 mm/h indicator, averaged "
            "over all valid samples. This is a joint dry-weighted quantity, not a conditional mean on dry weather.",
        "lowest_level_interpretation": "Below-lowest-level CF is substituted upstream. Its share is "
            "interpolated through the 50 m height grid and four spatial corners; it is not independent "
            "sample count, atmospheric spatial support, uncertainty bounds, or measurement confidence.",
        "spatial_interpretation": "The upstream renderer accepts finite corner weights totaling > 0.5 "
            "and renormalizes them. Per-pixel complete native support is not encoded in this 19-band raster. "
            "A separate exact-artifact replay may establish support for that artifact; grid spacing alone cannot.",
        "height_interpretation": "The evaluation surface is DSM + 0 m. DSM may include vegetation and "
            "structures; bare-earth and understory conditions are not resolved. Vertical datum alignment is unverified.",
        "calibration_interpretation": "Research prototype with no empirical calibration to observed fog "
            "or liquid immersion. Passing structural and sampling audits does not validate predictive accuracy.",
        "bounds_interpretation": "No posterior-support or statistical confidence bounds are available. "
            "NaN retains unavailable values; small source rounding excursions within 1e-6 are preserved, not clipped.",
        "terrain_class_interpretation": "Kapos codes are read at native raster resolution, not averaged "
            "overviews. Code 0 is valid non-mountain land only inside the finite DSM domain; missing or sea is NaN.",
    }
    return {"layers": layers, "manifest": manifest}, grid
