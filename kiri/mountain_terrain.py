"""Descriptive terrain context for sampled mountain cloud diagnostics.

The model cloud field is already a function of longitude, latitude and DSM
height. Associations with these terrain descriptors do not identify drainage,
orographic lifting, exposure, or effects of terrain beyond that model.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.signal import fftconvolve

from kiri.product_export import validate_grid


RADIUS_M = 6_371_000.0
POSITION_LABELS = {1: "relative_low", 2: "relative_middle", 3: "relative_high"}
MODEL_METRICS = (
    "annual_model_cloud_fraction", "day_model_cloud_fraction",
    "night_model_cloud_fraction",
    *(f"monthly_model_cloud_fraction_{m:02d}" for m in range(1, 13)),
    "dry_weighted_model_cloud_fraction", "lowest_level_substitution_share",
)


def _geography(grid):
    grid = validate_grid(grid)
    h, w = grid["shape"]
    a, b, west, d, e, north = grid["transform"]
    if b != 0 or d != 0 or a <= 0 or e >= 0:
        raise ValueError("terrain analysis requires a north-up geographic grid")
    lat_edges = north + e * np.arange(h + 1)
    lon_edges = west + a * np.arange(w + 1)
    if np.max(np.abs(lat_edges)) > 90 or lon_edges[-1] - lon_edges[0] > 360:
        raise ValueError("grid extends beyond geographic bounds")
    lat = (lat_edges[:-1] + lat_edges[1:]) / 2
    lon = (lon_edges[:-1] + lon_edges[1:]) / 2
    dy = RADIUS_M * np.deg2rad(-e)
    dx_rows = RADIUS_M * np.deg2rad(a) * np.cos(np.deg2rad(lat))
    dx = RADIUS_M * np.deg2rad(a) * np.cos(np.deg2rad((lat_edges[0] + lat_edges[-1]) / 2))
    if dx <= 0 or np.any(dx_rows <= 0):
        raise ValueError("nonpositive geographic pixel spacing")
    area_rows = RADIUS_M**2 * np.deg2rad(a) * (
        np.sin(np.deg2rad(lat_edges[:-1])) - np.sin(np.deg2rad(lat_edges[1:]))) / 1e6
    areas = np.broadcast_to(area_rows[:, None], (h, w))
    return grid, lon, lat, dx, dy, dx_rows, areas


def _radius(value):
    if isinstance(value, (bool, np.bool_)) or not np.isfinite(value) or value <= 0 or int(value) != value:
        raise ValueError("radii must be positive integer metres")
    return int(value)


def _kernel(radius, dx, dy):
    ry, rx = int(np.floor(radius / dy)), int(np.floor(radius / dx))
    yy, xx = np.mgrid[-ry:ry + 1, -rx:rx + 1]
    kernel = ((xx * dx)**2 + (yy * dy)**2 <= radius**2).astype(float)
    kernel[ry, rx] = 0.0  # The evaluation pixel is not its own neighbour.
    if kernel.sum() == 0:
        raise ValueError("radius contains no neighbouring pixel centres")
    return kernel, ry, rx


def terrain_descriptors(dsm, grid, radii_m=(500, 2000), min_coverage=.9,
                        class_radius_m=2000, z_threshold=1.0):
    """Return terrain arrays and explicit computation metadata.

    TPI is centre height minus the area-weighted *mean* of finite neighbours.
    This differs from the median-based sampled-point TPI in local_relief.py.
    A complete tile window and minimum valid-neighbour fraction are both
    required. Ocean/missing neighbours are never assigned zero height.
    """
    if np.ma.isMaskedArray(dsm):
        raise ValueError("convert masked DSM values to explicit NaN")
    z = np.asarray(dsm, dtype=float)
    grid, lon, lat, dx, dy, dx_rows, areas = _geography(grid)
    if z.shape != tuple(grid["shape"]) or np.isinf(z).any():
        raise ValueError("DSM shape mismatch or infinite height")
    if min(z.shape) < 3 or not np.isfinite(z).any():
        raise ValueError("DSM needs a finite domain and at least three rows and columns")
    radii = tuple(_radius(r) for r in radii_m)
    radius = _radius(class_radius_m)
    if not radii or len(set(radii)) != len(radii) or radius not in radii:
        raise ValueError("unique radii must include the classification radius")
    class_radius_m = radius
    if not np.isfinite(min_coverage) or not 0 < min_coverage <= 1:
        raise ValueError("min_coverage must be in (0,1]")
    if not np.isfinite(z_threshold) or z_threshold <= 0:
        raise ValueError("z_threshold must be finite and positive")

    valid = np.isfinite(z)
    gradient = np.zeros(z.shape, bool)
    gradient[1:-1, 1:-1] = (
        valid[1:-1, 1:-1] & valid[:-2, 1:-1] & valid[2:, 1:-1]
        & valid[1:-1, :-2] & valid[1:-1, 2:])
    east = np.full(z.shape, np.nan)
    north = np.full(z.shape, np.nan)
    east[1:-1, 1:-1] = (z[1:-1, 2:] - z[1:-1, :-2]) / (2 * dx_rows[1:-1, None])
    north[1:-1, 1:-1] = (z[:-2, 1:-1] - z[2:, 1:-1]) / (2 * dy)
    slope = np.where(gradient, np.degrees(np.arctan(np.hypot(east, north))), np.nan)
    aspect = np.where(gradient & (np.hypot(east, north) > 1e-12),
                      np.mod(np.degrees(np.arctan2(-east, -north)), 360), np.nan)
    layers = {"slope_deg": slope.astype(np.float32), "aspect_deg": aspect.astype(np.float32),
              "gradient_supported": gradient}
    reference = float(np.mean(z[valid]))
    shifted = np.where(valid, z - reference, 0.0)
    valid_area = np.where(valid, areas, 0.0)
    kernel_metadata = {}
    for radius in radii:
        kernel, ry, rx = _kernel(radius, dx, dy)
        n_kernel = int(kernel.sum())
        counts = np.rint(np.clip(fftconvolve(valid.astype(float), kernel, mode="same"), 0, n_kernel))
        coverage = counts / n_kernel
        tile_complete = np.zeros(z.shape, bool)
        if z.shape[0] > 2 * ry and z.shape[1] > 2 * rx:
            tile_complete[ry:z.shape[0] - ry, rx:z.shape[1] - rx] = True
        weights = fftconvolve(valid_area, kernel, mode="same")
        first = fftconvolve(shifted * valid_area, kernel, mode="same")
        second = fftconvolve(shifted**2 * valid_area, kernel, mode="same")
        supported = valid & tile_complete & (coverage >= min_coverage)
        mean = np.zeros(z.shape)
        moment2 = np.zeros(z.shape)
        np.divide(first, weights, out=mean, where=supported)
        np.divide(second, weights, out=moment2, where=supported)
        std = np.sqrt(np.maximum(moment2 - mean**2, 0))
        tpi = z - (mean + reference)
        normalized = np.full(z.shape, np.nan)
        stable = supported & (std > 1e-3)
        np.divide(tpi, std, out=normalized, where=stable)
        # Exactly flat neighbourhoods have a neutral position. An isolated
        # spike over a constant neighbourhood has undefined standardized TPI.
        flat = supported & (std <= 1e-3) & (np.abs(tpi) <= 1e-3)
        normalized[flat] = 0.0
        layers[f"tpi_{radius}m"] = np.where(supported, tpi, np.nan).astype(np.float32)
        layers[f"tpi_z_{radius}m"] = normalized.astype(np.float32)
        layers[f"neighbourhood_sd_{radius}m"] = np.where(supported, std, np.nan).astype(np.float32)
        layers[f"neighbourhood_coverage_{radius}m"] = np.where(valid, coverage, np.nan).astype(np.float32)
        layers[f"tile_window_complete_{radius}m"] = tile_complete & valid
        kernel_metadata[str(radius)] = {
            "radius_m": radius, "neighbour_pixel_centres": n_kernel,
            "row_reach_pixels": ry, "column_reach_pixels": rx,
        }
    scores = layers[f"tpi_z_{class_radius_m}m"]
    classes = np.where(np.isfinite(scores), 2.0, np.nan)
    classes[scores < -z_threshold] = 1
    classes[scores > z_threshold] = 3
    layers["terrain_position_class"] = classes.astype(np.float32)
    metadata = {
        "schema_version": "kiri.mountain_terrain_descriptor.v1",
        "radii_m": list(radii), "classification_radius_m": int(class_radius_m),
        "classification_z_threshold": float(z_threshold), "min_neighbourhood_coverage": float(min_coverage),
        "grid": grid, "sphere_radius_m": RADIUS_M, "kernel_pixel_dx_m_at_tile_midlatitude": float(dx),
        "pixel_dy_m": float(dy), "row_pixel_dx_m_range": [float(dx_rows.min()), float(dx_rows.max())],
        "east_west_kernel_scale_max_relative_deviation": float(np.max(np.abs(dx_rows / dx - 1))),
        "kernel": kernel_metadata,
        "layer_units": {
            "slope_deg": "degree", "aspect_deg": "degree clockwise from north",
            "gradient_supported": "boolean", "terrain_position_class": "category 1,2,3",
            **{f"tpi_{r}m": "m" for r in radii},
            **{f"tpi_z_{r}m": "1" for r in radii},
            **{f"neighbourhood_sd_{r}m": "m" for r in radii},
            **{f"neighbourhood_coverage_{r}m": "1" for r in radii},
            **{f"tile_window_complete_{r}m": "boolean" for r in radii}},
        "tpi_definition": "DSM centre minus area-weighted finite-neighbour mean; centre excluded. "
                          "Different from the median-based sampled-point TPI in kiri.local_relief.",
        "standardization": "Divide TPI by area-weighted population neighbour SD. SD <= 0.001 m "
                           "and |TPI| <= 0.001 m gives zero; other near-zero-SD cases are undefined.",
        "class_definition": {"1": "relative_low: z < -threshold",
                             "2": "relative_middle: -threshold <= z <= threshold",
                             "3": "relative_high: z > threshold"},
        "neighbourhood_support": "Valid DSM neighbour pixel count divided by all kernel pixel centres; "
                                  ">= the declared fraction AND all kernel positions inside the tile. "
                                  "Missing or water heights do not enter moments as zero.",
        "distance_approximation": "A circular kernel uses metre spacing at the tile midlatitude; "
                                  "east-west kernel distance is approximate away from that latitude. "
                                  "Height moments and comparisons use latitude-dependent spherical pixel area.",
        "gradient_definition": "Central differences; centre and four cardinal neighbours must be finite. "
                               "East-west spacing uses each row's latitude. Slope is in degrees; "
                               "downslope aspect is clockwise from north, undefined for flat pixels.",
        "interpretation": "Relative terrain position is not a hydrologic valley/ridge classification "
                          "and does not measure observed wind exposure or cold-air drainage.",
    }
    return layers, metadata


def _mean(values, mask, area):
    ok = mask & np.isfinite(values)
    if not ok.any():
        return None
    return float(np.average(values[ok], weights=area[ok]))


def _group_rows(model, terrain, mask, area, longitude, latitude, radius, elevation=False):
    z, classes = model["dsm_height_m"], terrain["terrain_position_class"]
    if elevation:
        bins = sorted(np.unique(np.floor(z[mask] / 250).astype(int)))
    else:
        bins = [None]
    total_area = float(area[mask].sum())
    rows = []
    for band in bins:
        selected = mask if band is None else mask & (z >= 250 * band) & (z < 250 * (band + 1))
        for code, label in POSITION_LABELS.items():
            cell = selected & (classes == code)
            if not cell.any():
                continue
            result = {"class_code": code, "terrain_position": label}
            if band is not None:
                result.update(elevation_lo_m=int(250 * band), elevation_hi_m=int(250 * (band + 1)))
            result.update(
                pixels=int(cell.sum()), area_km2=float(area[cell].sum()),
                area_share_analysis=float(area[cell].sum() / total_area),
                mean_dsm_m=_mean(z, cell, area), mean_slope_deg=_mean(terrain["slope_deg"], cell, area),
                mean_lon_deg=_mean(longitude, cell, area), mean_lat_deg=_mean(latitude, cell, area),
                mean_tpi_m=_mean(terrain[f"tpi_{radius}m"], cell, area),
                mean_tpi_z=_mean(terrain[f"tpi_z_{radius}m"], cell, area),
                **{metric: _mean(model[metric], cell, area) for metric in MODEL_METRICS})
            rows.append(result)
    return rows


def matched_position_contrasts(model, classes, mask, grid, height_bin_m=50):
    """Standardize high/low descriptive means to common stencil-height bins.

    Each bin receives min(high area, low area) as its weight for *both* groups.
    Exact height and bilinear weights may still differ inside a common bin.
    Pixel counts and overlap areas describe spatial support, not replication.
    """
    width = _radius(height_bin_m)
    grid, lon, lat, dx, dy, dx_rows, areas = _geography(grid)
    z = np.asarray(model["dsm_height_m"])
    if z.shape != tuple(grid["shape"]) or np.asarray(classes).shape != z.shape or np.asarray(mask).shape != z.shape:
        raise ValueError("matched comparison shape mismatch")
    if np.asarray(mask).dtype != bool:
        raise ValueError("matched mask must be boolean")
    longitude, latitude = np.meshgrid(lon, lat)
    eligible = mask & np.isfinite(z) & np.isin(classes, [1, 3])
    for metric in MODEL_METRICS:
        values = np.asarray(model[metric])
        if values.shape != z.shape:
            raise ValueError("model metric shape mismatch: " + metric)
        eligible &= np.isfinite(values)
    high_all = eligible & (classes == 3)
    low_all = eligible & (classes == 1)
    total_high_area = float(areas[high_all].sum())
    total_low_area = float(areas[low_all].sum())
    definitions = {
        "strata": f"Same four-corner ERA5 interpolation stencil and same left-closed {width} m DSM height bin.",
        "height_bin_m": width, "metric_quantity": "model_cloud_fraction_diagnostic",
        "standardization_weight": "For every shared bin b, w_b = min(area_high_b, area_low_b). "
                                  "For each group g, standardized_mean_g = sum(w_b * area_mean_gb) / sum(w_b).",
        "interpretation": "Descriptive contrast of existing model values only. The source model uses "
                          "longitude, latitude and DSM height; it has no local TPI, slope or aspect predictor. "
                          "Exact DSM heights and interpolation weights still differ within matched bins. "
                          "No causal terrain effect, independent pixel sample size, or p-value is inferred.",
    }
    if not eligible.any():
        return {**definitions, "status": "no_shared_bins", "shared_bins": 0,
                "total_high_area_km2": total_high_area, "total_low_area_km2": total_low_area,
                "metrics": {}, "bins": []}, []
    row, col = np.where(eligible)
    longitude_values, latitude_values = longitude[eligible], latitude[eligible]
    stencil = np.floor((latitude_values + 90) * 4).astype(np.int64) * 1440
    stencil += np.floor(np.mod(longitude_values, 360) * 4).astype(np.int64)
    height = np.floor(z[eligible] / width).astype(np.int64)
    pairs, inverse = np.unique(np.stack([stencil, height], axis=1), axis=0, return_inverse=True)
    area = areas[eligible]
    code = classes[eligible]
    ng = len(pairs)
    sums = {}
    sources = {"dsm_m": z[eligible], "lon_deg": longitude_values, "lat_deg": latitude_values,
               **{metric: np.asarray(model[metric])[eligible] for metric in MODEL_METRICS}}
    for group, group_code in (("high", 3), ("low", 1)):
        active = code == group_code
        weights = np.where(active, area, 0.0)
        area_sum = np.bincount(inverse, weights=weights, minlength=ng)
        counts = np.bincount(inverse, weights=active.astype(int), minlength=ng).astype(int)
        means = {}
        for name, values in sources.items():
            value_sum = np.bincount(inverse, weights=weights * values, minlength=ng)
            means[name] = np.divide(value_sum, area_sum, out=np.full(ng, np.nan), where=area_sum > 0)
        sums[group] = {"areas": area_sum, "counts": counts, "means": means}
    shared = (sums["high"]["areas"] > 0) & (sums["low"]["areas"] > 0)
    indices = np.flatnonzero(shared)
    rows = []
    for index in indices:
        stencil_id, band = (int(v) for v in pairs[index])
        iy, ix = divmod(stencil_id, 1440)
        west = ix / 4
        west = west - 360 if west >= 180 else west
        record = {"native_stencil_id": stencil_id, "stencil_west_lon_deg": west,
                  "stencil_south_lat_deg": iy / 4 - 90, "height_bin_lo_m": band * width,
                  "height_bin_hi_m": (band + 1) * width}
        for group in ("high", "low"):
            record[group + "_pixels"] = int(sums[group]["counts"][index])
            record[group + "_area_km2"] = float(sums[group]["areas"][index])
            for name, values in sums[group]["means"].items():
                record[group + "_mean_" + name] = float(values[index])
        record["balanced_area_weight_km2"] = min(record["high_area_km2"], record["low_area_km2"])
        for name in sources:
            record["high_minus_low_" + name] = record["high_mean_" + name] - record["low_mean_" + name]
        rows.append(record)
    if not rows:
        return {**definitions, "status": "no_shared_bins", "shared_bins": 0,
                "total_high_area_km2": total_high_area, "total_low_area_km2": total_low_area,
                "metrics": {}, "bins": []}, []
    weights = np.minimum(sums["high"]["areas"][shared], sums["low"]["areas"][shared])
    metrics = {}
    for name in sources:
        high = float(np.average(sums["high"]["means"][name][shared], weights=weights))
        low = float(np.average(sums["low"]["means"][name][shared], weights=weights))
        metrics[name] = {"high_standardized_mean": high, "low_standardized_mean": low,
                         "high_minus_low": high - low}
    high_retained = float(sums["high"]["areas"][shared].sum())
    low_retained = float(sums["low"]["areas"][shared].sum())
    report = {
        **definitions, "status": "computed", "shared_bins": len(rows),
        "shared_native_stencils": int(len(np.unique(pairs[shared, 0]))),
        "total_high_area_km2": total_high_area, "total_low_area_km2": total_low_area,
        "high_retained_area_km2": high_retained, "low_retained_area_km2": low_retained,
        "high_retained_area_share": high_retained / total_high_area,
        "low_retained_area_share": low_retained / total_low_area,
        "balanced_area_per_group_km2": float(weights.sum()),
        "high_balanced_area_share": float(weights.sum() / total_high_area),
        "low_balanced_area_share": float(weights.sum() / total_low_area),
        "within_bin_dsm_difference_m_range": [
            min(r["high_minus_low_dsm_m"] for r in rows), max(r["high_minus_low_dsm_m"] for r in rows)],
        "metrics": metrics, "bins": rows,
    }
    return report, rows


def _sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def analyze_product(product_dir, radii_m=(500, 2000), min_coverage=.9,
                    class_radius_m=2000, z_threshold=1.0):
    """Return terrain arrays, a JSON-safe report, and three table row lists."""
    radii_m = tuple(_radius(r) for r in radii_m)
    class_radius_m = _radius(class_radius_m)
    root = Path(product_dir)
    manifest = json.loads((root / "manifest.json").read_text())
    metadata = manifest["metadata"]
    if metadata.get("quantity_kind") != "model_cloud_fraction_diagnostic":
        raise ValueError("expected sampled model cloud fraction diagnostics")
    names = (*MODEL_METRICS, "dsm_height_m", "mountain_class")
    with np.load(root / "summary.npz", allow_pickle=False) as archive:
        if not set(names).issubset(archive.files):
            raise ValueError("required model diagnostic layers are missing")
        model = {name: archive[name] for name in names}
    grid, lon, lat, dx, dy, dx_rows, area = _geography(manifest["grid"])
    for name, values in model.items():
        if values.shape != tuple(grid["shape"]) or np.isinf(values).any():
            raise ValueError("non-finite infinity or invalid model layer shape: " + name)
    terrain, description = terrain_descriptors(
        model["dsm_height_m"], grid, radii_m, min_coverage, class_radius_m, z_threshold)
    valid = np.isfinite(model["dsm_height_m"])
    mountain = valid & (model["mountain_class"] > 0)
    common = mountain.copy()
    for values in model.values():
        common &= np.isfinite(values)
    analysis = common & terrain["gradient_supported"] & np.isfinite(terrain["terrain_position_class"])
    for radius in radii_m:
        analysis &= np.isfinite(terrain[f"tpi_z_{radius}m"])
    terrain["mountain_common_mask"] = common
    terrain["terrain_analysis_mask"] = analysis
    description["layer_units"].update(mountain_common_mask="boolean", terrain_analysis_mask="boolean")
    longitude, latitude = np.meshgrid(lon, lat)
    grouped = _group_rows(model, terrain, analysis, area, longitude, latitude, class_radius_m)
    elevation = _group_rows(model, terrain, analysis, area, longitude, latitude, class_radius_m, True)
    matched, contrasts = matched_position_contrasts(model, terrain["terrain_position_class"], analysis, grid)
    raw_difference = {}
    groups = {row["class_code"]: row for row in grouped}
    if 1 in groups and 3 in groups:
        for metric in ("mean_dsm_m", "mean_lon_deg", "mean_lat_deg", *MODEL_METRICS):
            raw_difference[metric] = groups[3][metric] - groups[1][metric]
    common_area = float(area[common].sum())
    report = {
        "schema_version": "kiri.mountain_terrain_report.v1",
        "status": "computed" if analysis.any() else "no_supported_mountain_pixels",
        "source_period": metadata["source_period"],
        "source_metadata": metadata,
        "source_files": {name: {"sha256": _sha256(root / name), "size_bytes": (root / name).stat().st_size}
                         for name in ("summary.npz", "manifest.json")},
        "terrain_definition": description,
        "domain": {
            "finite_dsm_pixels": int(valid.sum()), "mountain_pixels": int(mountain.sum()),
            "mountain_common_pixels": int(common.sum()), "terrain_analysis_pixels": int(analysis.sum()),
            "mountain_common_area_km2": common_area, "terrain_analysis_area_km2": float(area[analysis].sum()),
            "retained_mountain_area_share": float(area[analysis].sum() / common_area) if common_area else None,
            "eligibility": "Kapos mountain class > 0; common finite cloud diagnostics; supported central gradient; "
                           "complete tile windows and valid-neighbour coverage at every requested radius; "
                           "finite standardized relative position.",
        },
        "area_weighting": "Exact geographic pixel area on an assumed 6371 km sphere.",
        "temporal_aggregation": "Inherited monthly sampled means and non-leap month-day weighted annual/diel means; "
                                "no new time interpolation or duration estimate.",
        "class_summary": grouped, "elevation_class_summary": elevation,
        "unmatched_high_minus_low": raw_difference, "matched_comparison": matched,
        "interpretation": "This describes geographic associations within the existing x/y/DSM cloud diagnostic. "
                          "It does not test an independently modeled TPI mechanism or observed mountain fog. "
                          "Matched bins still allow different actual heights and bilinear interpolation weights; "
                          "pixel counts are spatial support, not independent observations.",
    }
    return terrain, report, {
        "terrain_class_summary": grouped, "elevation_terrain_summary": elevation,
        "matched_terrain_contrasts": contrasts,
    }


def build_terrain_product(terrain, report, provenance=None):
    """Format terrain descriptors/quality for the common single-indicator exporter.

    Boolean flags become 0/1 on the finite DSM domain. All indicators, including
    flags, are NaN outside that domain. Supported descriptor values are unchanged.
    """
    definition = report["terrain_definition"]
    grid = validate_grid(definition["grid"])
    radii = definition["radii_m"]
    domain = np.isfinite(terrain[f"neighbourhood_coverage_{radii[0]}m"])
    catalogue = {}

    def add(name, unit, japanese, description):
        catalogue[name] = {"id": name, "unit": unit, "display_name_ja": japanese,
                           "description": description}

    add("slope_deg", "deg", "DSM表面の傾斜",
        "Slope from central height differences; centre and four cardinal neighbours must be finite.")
    add("aspect_deg", "deg", "DSM表面の斜面方位",
        "Downslope aspect clockwise from north; undefined for flat or unsupported central gradients.")
    add("gradient_supported", "1", "勾配計算の近傍支持",
        "1 if the centre and four cardinal neighbours are finite and inside the tile, otherwise 0 "
        "on the DSM domain; not a model confidence or fog probability.")
    for radius in radii:
        add(f"tpi_{radius}m", "m", f"周辺{radius}mの平均からの相対高度",
            f"Centre DSM height minus the area-weighted mean of finite neighbours within {radius} m; "
            "centre excluded. Complete tile window and declared minimum coverage required.")
        add(f"tpi_z_{radius}m", "1", f"周辺{radius}mで標準化した相対高度",
            "TPI divided by population neighbour SD under the declared flat-neighbour rule; "
            "not a probability or statistical significance score.")
        add(f"neighbourhood_sd_{radius}m", "m", f"周辺{radius}mの高度標準偏差",
            "Area-weighted population SD of finite neighbour heights, excluding the centre; "
            "complete tile window and declared minimum coverage required.")
        add(f"neighbourhood_coverage_{radius}m", "1", f"周辺{radius}mのDSM支持割合",
            "Finite neighbour count divided by all geometric kernel pixel centres. "
            "Missing neighbours and positions outside the tile count against coverage.")
        add(f"tile_window_complete_{radius}m", "1", f"周辺{radius}mのタイル内完結",
            "1 if all geometric kernel positions lie inside the tile, otherwise 0 on the DSM domain. "
            "This does not assert that all neighbours have finite DSM values.")
    add("terrain_position_class", "1", "周辺に対する相対地形区分",
        "1=relative low, 2=relative middle, 3=relative high using the stated radius and standardized "
        "TPI thresholds. NaN=unsupported. Not a hydrological valley/ridge classification.")
    add("mountain_common_mask", "1", "山岳・気象指標の共通対象",
        "1 if source mountain class is positive and all compared source diagnostics are finite, "
        "otherwise 0 on the DSM domain; no terrain-neighbour support is asserted by this flag.")
    add("terrain_analysis_mask", "1", "地形比較の対象",
        "1 for mountain common pixels with supported central gradient and finite standardized "
        "TPI at every declared radius; otherwise 0 on the DSM domain.")
    if set(terrain) != set(catalogue):
        raise ValueError("terrain layers do not match the descriptor catalogue")
    layers = {}
    for name, values in terrain.items():
        if np.ma.isMaskedArray(values):
            raise ValueError("terrain masked values must be explicit NaN")
        array = np.asarray(values, dtype=float)
        if array.shape != tuple(grid["shape"]) or np.isinf(array).any():
            raise ValueError("invalid terrain layer: " + name)
        layers[name] = np.where(domain, array, np.nan)
    source = report["source_metadata"]
    metadata = {
        "status": "research_prototype", "quantity_kind": "terrain_diagnostic",
        "input_time_support": "static_terrain",
        "target_definition": "DSM terrain descriptors and computation-support flags",
        "terrain_kind": "dsm", "terrain_source": source.get("terrain_source", "Source product DSM"),
        "native_support": "Source DSM on the declared geographic grid; central-difference gradients "
                          "and circular neighbour kernels at declared radii. Kernel distance uses "
                          "tile-midlatitude metre spacing; area weights vary with latitude.",
        "model_version": "kiri.mountain_terrain/v1",
        "validation_scope": "Numerical terrain calculations and output consistency only; "
                            "no new independent terrain or observed mountain-fog validation.",
        "associated_cloud_source_period": report["source_period"],
        "source_product_files": report["source_files"],
        "terrain_definition": definition,
        "provenance": {} if provenance is None else provenance,
    }
    manifest = {
        "schema_version": "kiri.terrain_product.v1", "metadata": metadata,
        "indicators": list(catalogue.values()),
        "quantity_interpretation": "Static DSM terrain context, separate from model cloud fraction, "
                                   "fog probability, event duration and liquid water amount.",
        "support_interpretation": "Flags are 0 or 1 within the finite source DSM domain; coverage is "
                                  "a neighbour-data fraction. All indicators are NaN outside that domain. "
                                  "Unsupported terrain descriptors remain NaN; zero flags do not mean zero terrain effect.",
        "height_interpretation": "DSM includes its source surface features. TPI is a relative height "
                                 "difference to area-weighted neighbourhood mean; it is not above-ground height.",
        "position_interpretation": definition["interpretation"],
        "distance_interpretation": definition["distance_approximation"],
        "classification_interpretation": "Relative low/middle/high uses the recorded standardized "
                                         "TPI definition and thresholds. Code 0 is not a valid position class.",
    }
    return {"layers": layers, "manifest": manifest}, grid
