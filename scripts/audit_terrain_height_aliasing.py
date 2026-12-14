"""Within-model decomposition of terrain-group contrasts after height standardization.

This resamples the frozen MCI climatology at each pixel's 50 m bin midpoint.
Longitude, latitude, time aggregation and source data stay fixed.  The result
describes sensitivity of an existing model diagnostic to height placement; it
is not a causal terrain effect or validation against observed mountain fog.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import tempfile

import numpy as np

from kiri.mci_sampling_audit import audit_mci_sampling
from kiri.mountain_terrain import MODEL_METRICS, matched_position_contrasts
from kiri.product_export import _publish_new_directory, validate_grid


FROZEN_COMMIT = "dd9cbd4d9b1d86d2d524bcd719915fb195a09e64"
FROZEN_CORE_SHA256 = "327d3d770f67fe281bbc8c33ba686b1683b73718950e9077d6970a0f22f28464"
METRICS = ["annual_model_cloud_fraction"]
METRICS += [f"monthly_model_cloud_fraction_{m:02d}" for m in range(1, 13)]
METRICS += ["day_model_cloud_fraction", "night_model_cloud_fraction"]


def common_height_midpoints(height, bin_width_m=50.0):
    """Midpoints of left-closed, right-open altitude bins anchored at zero."""
    if isinstance(bin_width_m, (bool, np.bool_)) or not np.isfinite(bin_width_m) or bin_width_m <= 0:
        raise ValueError("height bin width must be finite and positive")
    height = np.asarray(height, dtype=float)
    return np.where(np.isfinite(height),
                    np.floor(height / bin_width_m) * bin_width_m + bin_width_m / 2,
                    np.nan)


def _finite_weighted_mean(value, area):
    if len(value) == 0 or not np.isfinite(value).all() or not np.isfinite(area).all():
        raise ValueError("a stratum mean requires finite values and areas")
    if (area <= 0).any():
        raise ValueError("pixel areas must be positive")
    return float(np.average(value, weights=area))


def paired_height_decomposition(
        original, standardized, height, longitude, latitude, area,
        terrain_class, eligible, *, low_code=-1, high_code=1,
        bin_width_m=50.0, min_pixels=1):
    """Match relative low/high positions on ERA5 corner set and height bin.

    All metrics share one complete original/standardized support mask.
    Strata are weighted by min(low area, high area), not by pixel replication.
    Returned counts are fine-grid coverage, never independent observations.
    """
    if set(original) != set(standardized) or not original:
        raise ValueError("original and standardized metric sets must match")
    if not isinstance(min_pixels, int) or isinstance(min_pixels, bool) or min_pixels < 1:
        raise ValueError("min_pixels must be a positive integer")
    arrays = [np.asarray(a) for a in (height, longitude, latitude, area, terrain_class, eligible)]
    shape = arrays[0].shape
    if any(a.shape != shape for a in arrays):
        raise ValueError("coordinate, class, area and eligibility shapes must agree")
    h, lon, lat, weights, classes, requested = arrays
    if requested.dtype.kind != "b":
        raise ValueError("eligible must be a boolean array")
    if low_code == high_code:
        raise ValueError("low/high codes must differ")
    common_height_midpoints(h, bin_width_m)  # validate width independently of data
    base = requested & np.isin(classes, [low_code, high_code])
    base &= np.isfinite(h) & np.isfinite(lon) & np.isfinite(lat)
    base &= np.isfinite(weights) & (weights > 0)
    if np.any(base & ((lat < -90) | (lat > 90))):
        raise ValueError("latitude outside its geographic domain")
    values, adjusted = {}, {}
    old_support = base.copy()
    for key in original:
        values[key] = np.asarray(original[key], dtype=float)
        adjusted[key] = np.asarray(standardized[key], dtype=float)
        if values[key].shape != shape or adjusted[key].shape != shape:
            raise ValueError("metric arrays must match the terrain shape")
        old_support &= np.isfinite(values[key])
    common = old_support.copy()
    for key in adjusted:
        common &= np.isfinite(adjusted[key])
    flat = np.flatnonzero(common)
    if len(flat):
        x, y, z = lon.ravel()[flat], lat.ravel()[flat], h.ravel()[flat]
        strata = np.column_stack((np.floor((y + 90) * 4).astype(np.int64),
                                  np.floor(np.mod(x, 360) * 4).astype(np.int64),
                                  np.floor(z / bin_width_m).astype(np.int64)))
        unique, group = np.unique(strata, axis=0, return_inverse=True)
    else:
        unique, group = np.empty((0, 3), dtype=np.int64), np.empty(0, dtype=np.int64)
    rows = []
    matched = np.zeros(shape, dtype=bool)
    for index, (iy, ix, hb) in enumerate(unique):
        positions = flat[group == index]
        lo = positions[classes.ravel()[positions] == low_code]
        hi = positions[classes.ravel()[positions] == high_code]
        if len(lo) < min_pixels or len(hi) < min_pixels:
            continue
        al, ah = weights.ravel()[lo], weights.ravel()[hi]
        low_area, high_area = float(al.sum()), float(ah.sum())
        row = {
            "stencil_south_row": int(iy), "stencil_west_col": int(ix),
            "height_bin_low_m": float(hb * bin_width_m),
            "height_bin_high_m": float((hb + 1) * bin_width_m),
            "standardized_height_m": float((hb + .5) * bin_width_m),
            "low_pixels": len(lo), "high_pixels": len(hi),
            "low_area_km2": low_area, "high_area_km2": high_area,
            "shared_area_weight_km2": min(low_area, high_area),
        }
        for name, field in (("height_m", h), ("longitude", lon), ("latitude", lat)):
            row["low_mean_" + name] = _finite_weighted_mean(field.ravel()[lo], al)
            row["high_mean_" + name] = _finite_weighted_mean(field.ravel()[hi], ah)
            row["high_minus_low_" + name] = row["high_mean_" + name] - row["low_mean_" + name]
        for key in values:
            low_raw = _finite_weighted_mean(values[key].ravel()[lo], al)
            high_raw = _finite_weighted_mean(values[key].ravel()[hi], ah)
            low_std = _finite_weighted_mean(adjusted[key].ravel()[lo], al)
            high_std = _finite_weighted_mean(adjusted[key].ravel()[hi], ah)
            raw, standard = high_raw - low_raw, high_std - low_std
            row[key + "_raw_high_minus_low"] = raw
            row[key + "_standardized_high_minus_low"] = standard
            row[key + "_height_standardization_component"] = raw - standard
        rows.append(row)
        matched.ravel()[np.concatenate((lo, hi))] = True
    shared_weights = np.array([r["shared_area_weight_km2"] for r in rows])
    summaries = []
    for key in values:
        if rows:
            raw = float(np.average([r[key + "_raw_high_minus_low"] for r in rows], weights=shared_weights))
            standard = float(np.average([r[key + "_standardized_high_minus_low"] for r in rows], weights=shared_weights))
            component = float(np.average([r[key + "_height_standardization_component"] for r in rows], weights=shared_weights))
            closure = raw - standard - component
        else:
            raw = standard = component = closure = None
        summaries.append({
            "metric": key, "raw_high_minus_low": raw,
            "standardized_high_minus_low": standard,
            "height_standardization_component": component,
            "decomposition_closure_error": closure,
        })
    def count_area(mask):
        return {"pixels": int(mask.sum()), "area_km2": float(weights[mask].sum())}
    support = {
        "base_low_high": count_area(base),
        "original_complete_low_high": count_area(old_support),
        "common_complete_low_high": count_area(common),
        "lost_by_standardized_query": count_area(old_support & ~common),
        "matched_low_high": count_area(matched),
        "matched_low": count_area(matched & (classes == low_code)),
        "matched_high": count_area(matched & (classes == high_code)),
        "shared_strata": len(rows), "shared_area_weight_km2": float(shared_weights.sum()),
        "exact_original_support_preserved": bool(np.array_equal(old_support, common)),
    }
    return {"support": support, "metrics": summaries, "strata": rows}, common, matched


def _load_frozen_core(path):
    path = Path(path)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != FROZEN_CORE_SHA256:
        raise ValueError("source core does not match the reviewed frozen MCI SHA256")
    spec = importlib.util.spec_from_file_location("_kiri_mci_height_audit_frozen", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module, digest


def _write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def _write_csv(path, rows):
    if rows:
        with path.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


def _coordinates_and_area(grid):
    grid = validate_grid(grid)
    a, b, west, d, e, north = grid["transform"]
    if b != 0 or d != 0 or a <= 0 or e >= 0:
        raise ValueError("height audit requires north-up EPSG:4326")
    h, w = grid["shape"]
    latitude_edges = north + e * np.arange(h + 1)
    longitude = west + a * (np.arange(w) + .5)
    latitude = north + e * (np.arange(h) + .5)
    if np.any(np.abs(latitude_edges) > 90):
        raise ValueError("grid latitude outside the geographic domain")
    area_rows = 6371.0**2 * np.deg2rad(a) * (
        np.sin(np.deg2rad(latitude_edges[:-1])) - np.sin(np.deg2rad(latitude_edges[1:])))
    lon, lat = np.meshgrid(longitude, latitude)
    return lon, lat, np.broadcast_to(area_rows[:, None], (h, w))


def _query_complete(core, climatology, longitude, latitude, height, table_name):
    """Return only complete native-corner queries and the underlying weight audit."""
    values = climatology.query(longitude, latitude, height, table_name)
    tables = {"all": climatology.h_all, "diel": climatology.f_all}
    table = tables[table_name]
    ids, corner_weight = core.bilinear_corners(longitude, latitude)
    retained = np.zeros(values.shape, dtype=float)
    for corner in range(4):
        rows = climatology.cols.lookup(ids[corner])
        value = climatology._entry_value(table, rows, height)
        retained += np.where(np.isfinite(value), corner_weight[corner], 0.0)
    complete = np.abs(retained - 1) <= 1e-12
    finite = np.isfinite(values)
    diagnostics = {
        "table": table_name, "query_entries": int(values.size),
        "complete_native_weight_entries": int(complete.sum()),
        "rendered_partial_native_weight_entries": int((finite & ~complete).sum()),
        "unresolved_entries": int((~finite).sum()),
        "retained_native_weight_min": float(retained.min()) if retained.size else None,
        "retained_native_weight_max": float(retained.max()) if retained.size else None,
        "full_weight_tolerance": 1e-12,
    }
    return np.where(complete, values, np.nan), diagnostics


def _evaluate(core, climatology, lon, lat, height):
    monthly, support_all = _query_complete(core, climatology, lon, lat, height, "all")
    diel, support_diel = _query_complete(core, climatology, lon, lat, height, "diel")
    fields = {"annual_model_cloud_fraction": core.annual(monthly).astype(np.float32)}
    fields.update({f"monthly_model_cloud_fraction_{m:02d}": monthly[m-1] for m in range(1, 13)})
    fields["day_model_cloud_fraction"] = core.annual(diel[:, 0]).astype(np.float32)
    fields["night_model_cloud_fraction"] = core.annual(diel[:, 1]).astype(np.float32)
    return fields, [support_all, support_diel]


def _hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def analyze_height_aliasing(product, terrain_dir, core, climatology, bin_width_m=50):
    """Audit one fixed terrain-class cohort and return JSON plus compact arrays."""
    product, terrain_dir = Path(product), Path(terrain_dir)
    input_paths = {
        "product_manifest_sha256": product / "manifest.json",
        "product_npz_sha256": product / "summary.npz",
        "terrain_report_sha256": terrain_dir / "terrain_report.json",
        "terrain_npz_sha256": terrain_dir / "terrain.npz",
    }
    input_hashes = {name: _hash(path) for name, path in input_paths.items()}
    manifest = json.loads((product / "manifest.json").read_text())
    terrain_report = json.loads((terrain_dir / "terrain_report.json").read_text())
    meta, grid = manifest["metadata"], manifest["grid"]
    if meta["quantity_kind"] != "model_cloud_fraction_diagnostic":
        raise ValueError("expected model cloud diagnostic input")
    if meta["provenance"]["source_commit"] != FROZEN_COMMIT:
        raise ValueError("product does not reference the frozen MCI commit")
    definition = terrain_report["terrain_definition"]
    if definition["grid"] != grid:
        raise ValueError("terrain/product grids differ")
    for filename, digest_key in (("manifest.json", "product_manifest_sha256"),
                                 ("summary.npz", "product_npz_sha256")):
        if terrain_report["source_files"][filename]["sha256"] != input_hashes[digest_key]:
            raise ValueError("terrain descriptors came from a different source product")
    with np.load(product / "summary.npz", allow_pickle=False) as archive:
        model = {name: archive[name] for name in (*MODEL_METRICS, "dsm_height_m")}
    with np.load(terrain_dir / "terrain.npz", allow_pickle=False) as archive:
        classes = archive["terrain_position_class"]
        analysis = archive["terrain_analysis_mask"]
    height = model["dsm_height_m"]
    if any(a.shape != tuple(grid["shape"]) for a in (height, classes, analysis)):
        raise ValueError("terrain array/grid shape mismatch")
    if analysis.dtype.kind != "b":
        raise ValueError("terrain analysis mask must be boolean")
    longitude, latitude, areas = _coordinates_and_area(grid)
    eligible = analysis & np.isin(classes, [1, 3]) & np.isfinite(height)
    for metric in MODEL_METRICS:
        eligible &= np.isfinite(model[metric])
    row, col = np.where(eligible)
    target_height = common_height_midpoints(height[eligible], bin_width_m)
    replay, replay_support = _evaluate(core, climatology, longitude[eligible],
                                      latitude[eligible], height[eligible])
    standardized, standard_support = _evaluate(core, climatology, longitude[eligible],
                                               latitude[eligible], target_height)
    comparisons = {}
    for metric in METRICS:
        expected = model[metric][eligible]
        actual = replay[metric]
        matched_finite = np.isfinite(expected) & np.isfinite(actual)
        error = float(np.max(np.abs(expected[matched_finite] - actual[matched_finite]))) if matched_finite.any() else None
        if error is not None and error > 1e-7:
            raise ValueError("frozen source replay disagrees with product: " + metric)
        comparisons[metric] = {
            "compared_pixels": int(matched_finite.sum()),
            "replay_unresolved_or_partial_pixels": int((~np.isfinite(actual)).sum()),
            "maximum_absolute_error": error,
        }
    source_complete = np.logical_and.reduce([np.isfinite(replay[m]) for m in METRICS])
    compact_original = {m: model[m][eligible] for m in METRICS}
    audit, compact_common, compact_matched = paired_height_decomposition(
        compact_original, standardized, height[eligible], longitude[eligible],
        latitude[eligible], areas[eligible], classes[eligible], source_complete,
        low_code=1, high_code=3, bin_width_m=bin_width_m)
    audit["support"]["terrain_candidate_low_high"] = {
        "pixels": int(eligible.sum()), "area_km2": float(areas[eligible].sum())}
    audit["support"]["lost_by_original_query"] = {
        "pixels": int((~source_complete).sum()),
        "area_km2": float(areas[eligible][~source_complete].sum())}
    audit["support"]["exact_terrain_candidate_support_preserved"] = bool(
        source_complete.all() and compact_common.all())

    # Independently compare the raw result with the terrain module's matching
    # implementation, after applying the identical complete-query cohort.
    full_common = np.zeros(height.shape, dtype=bool)
    full_common[row[compact_common], col[compact_common]] = True
    reference, _ = matched_position_contrasts(model, classes, full_common, grid,
                                             height_bin_m=bin_width_m)
    if reference["shared_bins"] != audit["support"]["shared_strata"]:
        raise ValueError("height audit and terrain matching use different shared strata")
    agreement = {}
    for metric in audit["metrics"]:
        name = metric["metric"]
        raw = metric["raw_high_minus_low"]
        expected = reference["metrics"].get(name, {}).get("high_minus_low")
        error = abs(raw-expected) if raw is not None and expected is not None else None
        if (raw is None) != (expected is None) or (error is not None and error > 1e-12):
            raise ValueError("raw matched contrast disagrees with terrain matching: " + name)
        agreement[name] = error
    report = {
        "schema_version": "kiri.terrain_height_aliasing.v1",
        "status": "computed" if audit["support"]["shared_strata"] else "no_shared_bins",
        "tile": meta["provenance"]["tile_id"],
        "quantity_kind": meta["quantity_kind"],
        "source_period": meta["source_period"],
        "source_commit": FROZEN_COMMIT, "source_core_sha256": FROZEN_CORE_SHA256,
        "source_run_id": meta["provenance"]["source_run_id"],
        "grid": grid, "height_bin_m": bin_width_m,
        "terrain_definition": definition,
        "height_standardization": "At each original pixel longitude/latitude, re-query the frozen MCI "
            "climatology at 50*floor(original DSM/50)+25 metres. Terrain classes, original height-bin "
            "membership, horizontal coordinates and source inputs remain fixed.",
        "decomposition": "raw high-minus-low = same-bin-midpoint-height high-minus-low + "
            "height-standardization component; all terms use the same shared strata and "
            "min(high area, low area) weights.",
        "interpretation": "Order-dependent within-model diagnostic. The source field depends on "
            "longitude, latitude and queried height, without local TPI, slope or aspect predictors. "
            "Height-standardized residuals may reflect horizontal interpolation weights. "
            "No causal terrain effect, observed fog accuracy, or independent fine-pixel sample size "
            "is established. Terrain classes are not recomputed on a physically flattened landscape.",
        "support_interpretation": "Every original and standardized monthly/day/night query must retain "
            "native corner weight 1 within 1e-12. Original and standardized comparisons are recomputed "
            "on their common complete-query support. Missing and partial-support queries are not zero.",
        "source_replay": comparisons,
        "source_query_support": replay_support,
        "standardized_query_support": standard_support,
        "raw_matching_agreement_max_abs_error": agreement,
        "original_terrain_matched_comparison": {
            k: terrain_report["matched_comparison"].get(k)
            for k in ("shared_bins", "balanced_area_per_group_km2", "metrics")
        },
        **audit,
        "input_hashes": input_hashes,
    }
    arrays = {
        "row": row, "col": col, "terrain_position_class": classes[eligible],
        "original_dsm_m": height[eligible], "standardized_height_m": target_height,
        "common_support": compact_common, "matched_support": compact_matched,
        **{"standardized_" + m: standardized[m] for m in METRICS},
    }
    if any(_hash(path) != input_hashes[name] for name, path in input_paths.items()):
        raise ValueError("a product or terrain input changed during the height audit")
    return report, arrays


def run(products, terrain_dirs, acc_dir, core_path, output, bin_width_m=50):
    if len(products) != len(terrain_dirs) or not products:
        raise ValueError("each product must have one terrain directory")
    if bin_width_m != 50:
        raise ValueError("the frozen terrain comparison uses 50 m height bins")
    destination = Path(output).resolve()
    if os.path.lexists(destination):
        raise FileExistsError("output already exists: " + str(destination))
    core, digest = _load_frozen_core(core_path)
    periods = [json.loads((Path(p) / "manifest.json").read_text())["metadata"]["source_period"]
               for p in products]
    if any(period != periods[0] for period in periods):
        raise ValueError("all products need the same source period")
    source_audit = audit_mci_sampling(acc_dir, periods[0]["start_year"], periods[0]["end_year"])
    acc_dir = Path(acc_dir)
    accumulators = {f["month"]: core.Accumulator.load(acc_dir / f["path"])
                    for f in source_audit["source_files"] if f["role"] == "accumulator"}
    climatology = core.Climatology.from_months(accumulators)
    destination.parent.mkdir(parents=True, exist_ok=True)
    summaries = []
    with tempfile.TemporaryDirectory(prefix="." + destination.name + ".staging-",
                                     dir=destination.parent) as temporary:
        stage = Path(temporary)
        _write_json(stage / "sampling_audit.json", source_audit)
        seen = set()
        for product, terrain in zip(products, terrain_dirs):
            report, arrays = analyze_height_aliasing(product, terrain, core, climatology, bin_width_m)
            tile = report["tile"]
            if tile in seen or not tile.isalnum():
                raise ValueError("tile IDs must be unique safe alphanumeric names")
            seen.add(tile)
            folder = stage / tile
            folder.mkdir()
            _write_json(folder / "height_aliasing_report.json", report)
            _write_csv(folder / "height_aliasing_metrics.csv", report["metrics"])
            _write_csv(folder / "height_aliasing_strata.csv", report["strata"])
            np.savez_compressed(folder / "height_aliasing_values.npz", **arrays)
            summaries.append({
                "tile": tile, "status": report["status"], "support": report["support"],
                "annual": next(r for r in report["metrics"] if r["metric"] == METRICS[0]),
                "raw_matching_agreement_max_abs_error": max(
                    (v for v in report["raw_matching_agreement_max_abs_error"].values() if v is not None),
                    default=None),
            })
        summary = {
            "schema_version": "kiri.terrain_height_aliasing_summary.v1",
            "source_commit": FROZEN_COMMIT, "source_core_sha256": digest,
            "source_period": periods[0], "height_bin_m": bin_width_m,
            "interpretation": "Order-dependent within-model height standardization; not a causal terrain "
                              "effect or observed fog validation. See each tile report for exact support.",
            "tiles": summaries,
        }
        _write_json(stage / "summary.json", summary)
        _publish_new_directory(stage, destination)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--product", action="append", required=True)
    parser.add_argument("--terrain", action="append", required=True)
    parser.add_argument("--acc", required=True)
    parser.add_argument("--source-core", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    result = run(args.product, args.terrain, args.acc, args.source_core, args.output)
    print(json.dumps(result, indent=2, allow_nan=False))
