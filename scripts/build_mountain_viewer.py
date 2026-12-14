"""Build an offline terrain viewer from sampled-cloud product bundles.

Display vertices retain exact source pixel values. A mesh cell is drawn only
when every intervening native DSM pixel is finite; this prevents decimation
from connecting across ocean or missing terrain. The viewer does not estimate
any additional atmosphere, terrain, or fog quantity.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import tempfile

import numpy as np

from kiri.product_export import validate_grid


ANNUAL = "annual_model_cloud_fraction"
HEIGHT = "dsm_height_m"
CLASS = "mountain_class"
MONTHLY = tuple(f"monthly_model_cloud_fraction_{month:02d}" for month in range(1, 13))
METRICS = (
    ANNUAL, *MONTHLY, "day_model_cloud_fraction", "night_model_cloud_fraction",
    "night_minus_day_model_cloud_fraction", "monthly_range_model_cloud_fraction",
    "dry_weighted_model_cloud_fraction", "lowest_level_substitution_share", HEIGHT, CLASS,
)
TERRAIN_METRICS = (
    "slope_deg", "aspect_deg", "tpi_500m", "tpi_2000m", "tpi_z_500m", "tpi_z_2000m",
    "neighbourhood_sd_500m", "neighbourhood_sd_2000m", "terrain_position_class",
    "gradient_supported", "neighbourhood_coverage_500m", "neighbourhood_coverage_2000m",
    "tile_window_complete_500m", "tile_window_complete_2000m", "mountain_common_mask",
    "terrain_analysis_mask",
)
TERRAIN_FLAGS = frozenset(("gradient_supported", "tile_window_complete_500m",
                          "tile_window_complete_2000m", "mountain_common_mask", "terrain_analysis_mask"))
TERRAIN_COVERAGES = ("neighbourhood_coverage_500m", "neighbourhood_coverage_2000m")
SUPPORT_METRICS = frozenset(("lowest_level_substitution_share", *TERRAIN_FLAGS, *TERRAIN_COVERAGES))
POSITION = "terrain_position_class"


def _sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _native_cells_all(mask, rows, cols):
    """Check inclusive native rectangles between adjacent display vertices."""
    integral = np.pad(np.cumsum(np.cumsum(mask.astype(np.int64), 0), 1), ((1, 0), (1, 0)))
    r0, r1 = rows[:-1], rows[1:] + 1
    c0, c1 = cols[:-1], cols[1:] + 1
    count = (integral[np.ix_(r1, c1)] - integral[np.ix_(r0, c1)]
             - integral[np.ix_(r1, c0)] + integral[np.ix_(r0, c0)])
    return count == (r1-r0)[:, None] * (c1-c0)[None, :]


def _finite_list(values):
    values = np.asarray(values)
    return np.where(np.isfinite(values), values, None).tolist()


def _triangle_representatives(values, kind):
    """Represent faces without creating intermediate categories or wraparound angles."""
    values = np.asarray(values, dtype=float).reshape(-1, 3)
    valid = np.isfinite(values).all(axis=1)
    if kind == "category":
        a, b, c = values.T
        result = np.where((a == b) | (a == c), a, np.where(b == c, b, a))
    elif kind == "circular":
        radians = np.deg2rad(values)
        sine, cosine = np.sin(radians).mean(axis=1), np.cos(radians).mean(axis=1)
        valid &= np.hypot(sine, cosine) > 1e-12
        result = np.mod(np.rad2deg(np.arctan2(sine, cosine)), 360)
        result[np.isclose(result, 360, atol=1e-10, rtol=0)] = 0
    else:
        raise ValueError("unknown face representative kind")
    return np.where(valid, result, np.nan)


def _terrain(path, source_path, source_metadata, source_grid, domain):
    """Load the original descriptors, checking the identity of their cloud/DSM source."""
    from kiri.mountain_terrain import build_terrain_product

    path, source_path = Path(path), Path(source_path)
    report = json.loads((path / "terrain_report.json").read_text(encoding="utf-8"))
    if report.get("schema_version") != "kiri.mountain_terrain_report.v1" or report.get("status") != "computed":
        raise ValueError("terrain report must be a computed mountain terrain report")
    for name in ("manifest.json", "summary.npz"):
        if report.get("source_files", {}).get(name, {}).get("sha256") != _sha256(source_path / name):
            raise ValueError("terrain source-product hash does not match: " + name)
    if report.get("source_period") != source_metadata["source_period"]:
        raise ValueError("terrain associated cloud period does not match")
    provenance = {name: _sha256(path / name) for name in ("terrain.npz", "terrain_report.json")}
    with np.load(path / "terrain.npz", allow_pickle=False) as source:
        if set(source.files) != set(TERRAIN_METRICS):
            raise ValueError("viewer requires the 16 descriptors at 500 m and 2000 m")
        terrain = {key: source[key] for key in TERRAIN_METRICS}
    product, grid = build_terrain_product(terrain, report, provenance)
    if grid != source_grid:
        raise ValueError("terrain grid does not match the cloud/DSM product")
    layers, manifest = product["layers"], product["manifest"]
    if any(not np.array_equal(np.isfinite(layers[key]), domain) for key in TERRAIN_COVERAGES):
        raise ValueError("terrain DSM domain does not match the source DSM")
    for key in TERRAIN_FLAGS:
        if not np.isin(layers[key][domain], [0, 1]).all():
            raise ValueError("terrain support flags must be binary: " + key)
    for key in TERRAIN_COVERAGES:
        if np.any((layers[key][domain] < 0) | (layers[key][domain] > 1)):
            raise ValueError("terrain coverage must be between zero and one")
    for key, lower, upper in (("slope_deg", 0, 90), ("aspect_deg", 0, 360)):
        finite = layers[key][np.isfinite(layers[key])]
        if np.any((finite < lower) | (finite > upper)):
            raise ValueError("terrain angle out of range: " + key)
    if not np.isin(layers[POSITION][np.isfinite(layers[POSITION])], [1, 2, 3]).all():
        raise ValueError("relative terrain position must use codes 1, 2 or 3")
    for key in ("neighbourhood_sd_500m", "neighbourhood_sd_2000m"):
        if np.any(layers[key][np.isfinite(layers[key])] < 0):
            raise ValueError("terrain standard deviations must be nonnegative")
    export_path = path / "rasters/manifest.json"
    if export_path.exists():
        exported = json.loads(export_path.read_text(encoding="utf-8"))
        if (validate_grid(exported["grid"]) != grid
                or exported.get("metadata") != manifest["metadata"]
                or exported.get("indicators") != manifest["indicators"]):
            raise ValueError("exported terrain manifest differs from its source descriptors")
    definitions = {item["id"]: dict(item, quantity_kind="terrain_diagnostic",
                   input_time_support="static_terrain", source_id="terrain_descriptors")
                   for item in manifest["indicators"]}
    return layers, definitions, {
        "metadata": manifest["metadata"], "terrain_npz_sha256": provenance["terrain.npz"],
        "terrain_report_sha256": provenance["terrain_report.json"],
        "export_manifest_sha256": _sha256(export_path) if export_path.exists() else None,
        "quantity_interpretation": manifest["quantity_interpretation"],
        "support_interpretation": manifest["support_interpretation"],
    }


def _product(path, label, max_dimension, terrain_path=None):
    path = Path(path)
    manifest = json.loads((path / "manifest.json").read_text(encoding="utf-8"))
    metadata = manifest.get("metadata", {})
    if (metadata.get("quantity_kind") != "model_cloud_fraction_diagnostic"
            or metadata.get("terrain_kind") != "dsm"
            or metadata.get("height_reference") != "above_dsm"
            or metadata.get("height_m") != 0):
        raise ValueError("viewer requires model cloud diagnostics evaluated at DSM + 0 m")
    period = metadata.get("source_period")
    if (not isinstance(period, dict) or not all(isinstance(period.get(k), int)
            and not isinstance(period.get(k), bool) for k in ("start_year", "end_year"))
            or not 1 <= period["start_year"] <= period["end_year"] <= 9998):
        raise ValueError("source period must contain ordered integer years")
    grid = validate_grid(manifest["grid"])
    a, b, c, d, e, f = grid["transform"]
    if b != 0 or d != 0 or a <= 0 or e >= 0:
        raise ValueError("viewer requires a north-up geographic grid")
    catalog = manifest.get("indicators")
    if not isinstance(catalog, list) or any(not isinstance(x, dict) for x in catalog):
        raise ValueError("product needs an indicator catalog")
    definitions = {x.get("id"): x for x in catalog}
    if len(definitions) != len(catalog) or set(definitions) != set(METRICS):
        raise ValueError("viewer requires exactly the 21 sampled-cloud product indicators")
    with np.load(path / "summary.npz", allow_pickle=False) as source:
        if set(source.files) != set(METRICS):
            raise ValueError("manifest and NPZ indicator names must match")
        layers = {key: np.asarray(source[key], dtype=float) for key in METRICS}
    if any(v.shape != tuple(grid["shape"]) or np.isinf(v).any() for v in layers.values()):
        raise ValueError("layers must have the declared shape without infinite values")
    if definitions[HEIGHT].get("unit") != "m" or any(
            definitions[key].get("unit") != "1" for key in METRICS if key != HEIGHT):
        raise ValueError("unexpected diagnostic units")
    domain = np.isfinite(layers[HEIGHT])
    if not domain.any():
        raise ValueError("no finite DSM pixels")
    mountain = domain & np.isfinite(layers[CLASS]) & (layers[CLASS] > 0)
    classes = layers[CLASS][domain]
    if not np.isfinite(classes).all() or np.any((classes < 0) | (classes > 6) | (classes != np.floor(classes))):
        raise ValueError("mountain classes must be finite integer codes 0..6 within the DSM")
    definitions = {key: dict(value, source_id="sampled_cloud_product",
                   quantity_kind=("source_terrain_diagnostic" if key in (HEIGHT, CLASS)
                                  else "model_support_diagnostic" if key in SUPPORT_METRICS
                                  else "model_cloud_fraction_diagnostic"),
                   input_time_support="static_terrain" if key in (HEIGHT, CLASS) else "sampled_instants")
                   for key, value in definitions.items()}
    terrain_source = None
    if terrain_path is not None:
        terrain_layers, terrain_definitions, terrain_source = _terrain(
            terrain_path, path, metadata, grid, domain)
        layers.update(terrain_layers)
        definitions.update(terrain_definitions)
    rr, cc = np.where(domain)
    crop = [int(rr.min()), int(rr.max()+1), int(cc.min()), int(cc.max()+1)]
    stride = max(1, int(math.ceil(max(crop[1]-crop[0], crop[3]-crop[2]) / max_dimension)))
    rows = np.arange(crop[0], crop[1], stride, dtype=int)
    cols = np.arange(crop[2], crop[3], stride, dtype=int)
    if len(rows) < 2 or len(cols) < 2:
        raise ValueError("display requires at least two sampled rows and columns")
    sample_domain = domain[np.ix_(rows, cols)]
    flat = np.flatnonzero(sample_domain)
    if not len(flat):
        raise ValueError("decimation omitted all finite terrain; increase max_dimension")
    row_ids = rows[flat // len(cols)]
    col_ids = cols[flat % len(cols)]
    lon = c + a * (col_ids + .5)
    lat = f + e * (row_ids + .5)
    lon0, lat0 = float((lon.min()+lon.max())/2), float((lat.min()+lat.max())/2)
    if np.any(np.abs(lat) > 90) or abs(lat0) >= 89:
        raise ValueError("local metric viewer is limited to non-polar geographic tiles")
    x = 6371 * np.cos(np.deg2rad(lat0)) * np.deg2rad(lon-lon0)
    y = 6371 * np.deg2rad(lat-lat0)
    index = np.full(sample_domain.size, -1, dtype=int)
    index[flat] = np.arange(len(flat))
    index = index.reshape(sample_domain.shape)
    cells_ok = _native_cells_all(domain, rows, cols)
    mountain_cells = _native_cells_all(mountain, rows, cols)
    cy, cx = np.nonzero(cells_ok)
    # a,c,b and b,c,d orient faces upwards because native rows run north to south.
    cells_array = np.column_stack((index[cy, cx], index[cy, cx+1],
                                  index[cy+1, cx], index[cy+1, cx+1],
                                  mountain_cells[cy, cx].astype(int)))
    cells = cells_array.tolist()
    triangles = np.stack((cells_array[:, [0, 2, 1]], cells_array[:, [1, 2, 3]]), axis=1).reshape(-1, 3)
    values, invalid_cells, full_ranges = {}, {}, {}
    for key, layer in layers.items():
        values[key] = _finite_list(layer[row_ids, col_ids])
        valid = domain & np.isfinite(layer)
        support = _native_cells_all(valid, rows, cols)
        invalid_cells[key] = np.flatnonzero(~support[cy, cx]).tolist()
        finite = layer[valid]
        full_ranges[key] = ([float(finite.min()), float(finite.max())] if len(finite) else [None, None])
    face_values = {}
    for key in (CLASS, POSITION, "aspect_deg"):
        if key in layers:
            vertices = layers[key][row_ids, col_ids]
            representative = _triangle_representatives(vertices[triangles],
                "circular" if key == "aspect_deg" else "category")
            face_values[key] = _finite_list(representative)
    for key in TERRAIN_FLAGS:
        if key in layers:
            complete_support = _native_cells_all(domain & (layers[key] == 1), rows, cols)[cy, cx]
            face_values[key] = np.repeat(complete_support.astype(int), 2).tolist()
    visible_mountain = layers[CLASS][row_ids, col_ids] > 0
    possible = np.flatnonzero(visible_mountain & np.isfinite(layers[ANNUAL][row_ids, col_ids]))
    if not len(possible):
        possible = np.arange(len(flat))
    centre = [float(x[possible].mean()), float(y[possible].mean())]
    selected = int(possible[np.argmin((x[possible]-centre[0])**2 + (y[possible]-centre[1])**2)])
    source_provenance = metadata.get("provenance", {})
    result = {
        "label": label, "tile_id": str(source_provenance.get("tile_id", path.name)),
        "metadata": metadata, "definitions": definitions,
        "metadata_scope": "sampled_cloud_product_source",
        "terrain_source": terrain_source,
        "indicator_sources": {key: item["source_id"] for key, item in definitions.items()},
        "source_manifest_sha256": _sha256(path / "manifest.json"),
        "source_npz_sha256": _sha256(path / "summary.npz"),
        "source_grid": grid, "source_finite_dsm_pixels": int(domain.sum()),
        "source_mountain_pixels": int(mountain.sum()),
        "display": {"crop_row_col_exclusive": crop, "stride_pixels": stride,
                    "sample_grid_shape": [len(rows), len(cols)], "vertex_count": len(flat),
                    "mesh_cell_count": len(cells), "origin_lon": lon0, "origin_lat": lat0,
                    "source_spacing_arcsec": [a*3600, -e*3600],
                    "sample_spacing_arcsec": [a*3600*stride, -e*3600*stride],
                    "method": "Exact source pixel centres and values; regular decimation without averaging.",
                    "mesh_support": "Only rectangles whose intervening native DSM pixels are all finite are meshed. Colours also require all intervening native indicator pixels to be finite. Thin terrain may be omitted.",
                    "face_value_order": "Two triangles per cells entry: (a,c,b), then (b,c,d).",
                    "face_colouring": {
                        "continuous": "Vertex intensity interpolation for display only; point values remain exact source pixels.",
                        "category": "Most frequent category among the three retained triangle vertices; a three-way tie uses the first vertex. No intermediate numeric category is rendered.",
                        "aspect": "Circular mean of the three retained triangle vertices, using mean sine/cosine. Resultant length <= 1e-12 is undefined and shown grey. Directions are not linearly interpolated across north.",
                        "binary_support": "A face is coloured 1 only when every native pixel in its inclusive parent rectangle has flag 1; otherwise 0. Point values remain the individual pixel flags."},
                    "horizontal_coordinates": "Local equirectangular km; sphere radius 6371 km and cosine of the stated origin latitude."},
        "row": row_ids.tolist(), "col": col_ids.tolist(),
        "lon": lon.tolist(), "lat": lat.tolist(), "x_km": x.tolist(), "y_km": y.tolist(),
        "height_m": values[HEIGHT], "mountain_class": [int(v) for v in layers[CLASS][row_ids, col_ids]],
        "values": values, "cells": cells, "invalid_cells": invalid_cells, "face_values": face_values,
        "full_source_ranges": full_ranges, "initial_vertex": selected,
    }
    json.dumps(result, ensure_ascii=False, allow_nan=False)
    return result


def _discrete_scale(codes, colours, limits):
    """Place category boundaries halfway between their numeric codes."""
    start, end = limits
    result = [[0, colours[0]]]
    for i in range(len(codes)-1):
        boundary = ((codes[i]+codes[i+1])/2-start)/(end-start)
        result.extend([[boundary, colours[i]], [boundary, colours[i+1]]])
    result.append([1, colours[-1]])
    return result


def _metric_styles(products, order, colour_limits):
    def extent(keys, *, symmetric=False, step=1):
        values = [v for p in products for key in keys for v in p["full_source_ranges"][key]
                  if v is not None]
        bound = max([abs(v) for v in values] if symmetric else values, default=step)
        bound = max(step, math.ceil(bound/step)*step)
        return [-bound, bound] if symmetric else [0, bound]

    limits = dict(colour_limits)
    if len(order) > len(METRICS):
        limits.update({"slope": [0, 90], "aspect": [0, 360], "coverage": [0, 1], "binary": [0, 1],
                       "position": [1, 3], "tpi": extent(["tpi_500m", "tpi_2000m"], symmetric=True, step=50),
                       "tpi_z": extent(["tpi_z_500m", "tpi_z_2000m"], symmetric=True, step=.5),
                       "height_sd": extent(["neighbourhood_sd_500m", "neighbourhood_sd_2000m"], step=50)})
    diverging = [[0, "#2166ac"], [.5, "#f7f7f7"], [1, "#b35806"]]
    cyclic = [[0, "#c64173"], [.25, "#c49a27"], [.5, "#238c82"], [.75, "#556bb1"], [1, "#c64173"]]
    class_scale = _discrete_scale(list(range(7)),
        ["#d2d9d4", "#762a83", "#9970ab", "#c2a5cf", "#5aae61", "#1b7837", "#00441b"], [0, 6])
    styles = {}
    for key in order:
        unit = products[0]["definitions"][key]["unit"]
        group = "support" if key in SUPPORT_METRICS else "terrain" if key in (HEIGHT, CLASS, *TERRAIN_METRICS) else "cloud"
        style = {"group": group, "kind": "continuous", "limits": limits["cloud"],
                 "scale": "Viridis", "title": "雲量", "unit": unit, "digits": 6}
        if key == "night_minus_day_model_cloud_fraction":
            style.update(kind="diverging", limits=limits["difference"], scale=diverging, title="夜 − 昼")
        elif key == "monthly_range_model_cloud_fraction":
            style.update(title="月別差")
        elif key == "lowest_level_substitution_share":
            style.update(limits=limits["substitution"], scale="Cividis", title="代用率")
        elif key == HEIGHT:
            style.update(limits=limits["height"], scale="Earth", title="高度 (m)", digits=1)
        elif key == CLASS:
            style.update(kind="categorical", limits=limits["class"], scale=class_scale, title="Kapos",
                         digits=0, ticks=list(range(7)), tick_labels=["非山岳", *[f"K{i}" for i in range(1, 7)]])
        elif key == "slope_deg":
            style.update(limits=limits["slope"], scale="YlOrBr", title="傾斜 (°)", digits=1)
        elif key == "aspect_deg":
            style.update(kind="circular", limits=limits["aspect"], scale=cyclic, title="方位", digits=1,
                         ticks=[0, 90, 180, 270, 360], tick_labels=["北 0°", "東 90°", "南 180°", "西 270°", "北 360°"])
        elif key.startswith("tpi_z_"):
            style.update(kind="diverging", limits=limits["tpi_z"], scale=diverging, title="標準化TPI", digits=3)
        elif key.startswith("tpi_"):
            style.update(kind="diverging", limits=limits["tpi"], scale=diverging, title="TPI (m)", digits=1)
        elif key.startswith("neighbourhood_sd_"):
            style.update(limits=limits["height_sd"], scale="Cividis", title="高度SD (m)", digits=1)
        elif key in TERRAIN_COVERAGES:
            style.update(limits=limits["coverage"], scale="Cividis", title="DSM支持割合")
        elif key == POSITION:
            style.update(kind="categorical", limits=limits["position"],
                         scale=_discrete_scale([1, 2, 3], ["#3b7ba8", "#d2d9dc", "#ca7a27"], [1, 3]),
                         title="相対地形", digits=0, ticks=[1, 2, 3], tick_labels=["低い", "中間", "高い"])
        elif key in TERRAIN_FLAGS:
            style.update(kind="binary", limits=limits["binary"],
                         scale=_discrete_scale([0, 1], ["#d9d9d9", "#176e64"], [0, 1]),
                         title="計算条件", digits=0, ticks=[0, 1], tick_labels=["0: 条件外", "1: 条件内"])
        styles[key] = style
    return styles


def prepare_payload(product_dirs, labels, max_dimension=160, terrain_dirs=None):
    """Read products and return finite, JSON-safe display data and provenance."""
    if (not isinstance(max_dimension, int) or isinstance(max_dimension, bool)
            or not 2 <= max_dimension <= 300):
        raise ValueError("max_dimension must be an integer from 2 to 300")
    if len(product_dirs) != len(labels) or not product_dirs:
        raise ValueError("provide a label for each product")
    if any(not isinstance(label, str) or not label.strip() for label in labels):
        raise ValueError("labels must be nonempty strings")
    if terrain_dirs is None:
        terrain_dirs = [None] * len(product_dirs)
    elif len(terrain_dirs) != len(product_dirs) or any(path is None for path in terrain_dirs):
        raise ValueError("provide one terrain directory for every product, or omit terrain entirely")
    products = [_product(path, label, max_dimension, terrain_path)
                for path, label, terrain_path in zip(product_dirs, labels, terrain_dirs)]
    periods = {json.dumps(p["metadata"]["source_period"], sort_keys=True) for p in products}
    if len(periods) != 1:
        raise ValueError("one viewer must use a common source period")
    cloud = [key for key in METRICS if key not in (
        "night_minus_day_model_cloud_fraction", "lowest_level_substitution_share", HEIGHT, CLASS)]
    cloud_max = max([p["full_source_ranges"][k][1] for p in products for k in cloud
                     if p["full_source_ranges"][k][1] is not None] or [.05])
    difference_max = max([abs(v) for p in products
                          for v in p["full_source_ranges"]["night_minus_day_model_cloud_fraction"]
                          if v is not None] or [.005])
    height_max = max(p["full_source_ranges"][HEIGHT][1] for p in products)
    height_min = min(p["full_source_ranges"][HEIGHT][0] for p in products)
    order = [*METRICS, *(TERRAIN_METRICS if terrain_dirs[0] is not None else ())]
    colour_limits = {"cloud": [0, max(.05, math.ceil(cloud_max/.05)*.05)],
                     "difference": [-max(.005, math.ceil(difference_max/.005)*.005),
                                    max(.005, math.ceil(difference_max/.005)*.005)],
                     "substitution": [0, 1], "height": [min(0, height_min), max(1, height_max)],
                     "class": [0, 6]}
    styles = _metric_styles(products, order, colour_limits)
    groups = [{"id": group, "label": label, "metrics": [key for key in order if styles[key]["group"] == group]}
              for group, label in [("cloud", "雲量・季節"), ("terrain", "地形"), ("support", "計算支持・対象範囲")]]
    return {
        "schema_version": "kiri.mountain_viewer.v2",
        "source_period": products[0]["metadata"]["source_period"], "products": products,
        "source_period_scope": "sampled_cloud_indicators; terrain descriptors are static",
        "metric_order": order, "metric_groups": groups, "metric_styles": styles,
        "colour_limits": colour_limits,
        "interpretation": "DSM terrain with sampled model diagnostics draped on it, not a cloud volume. No interpolation across native missing terrain or missing indicator cells. Display vertices are decimated source pixels, not new atmospheric observations.",
    }


def _json_for_html(payload):
    """Keep data text from terminating its script element."""
    text = json.dumps(payload, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    for old, new in (("<", "\\u003c"), (">", "\\u003e"), ("&", "\\u0026"),
                     ("\u2028", "\\u2028"), ("\u2029", "\\u2029")):
        text = text.replace(old, new)
    return text


def build_viewer(product_dirs, labels, output, max_dimension=160, terrain_dirs=None):
    """Write one standalone HTML atomically, preserving an existing output."""
    output = Path(output)
    if os.path.lexists(output):
        raise FileExistsError("output already exists: " + str(output))
    payload = prepare_payload(product_dirs, labels, max_dimension, terrain_dirs)
    try:
        import plotly
        from plotly.offline.offline import get_plotlyjs
    except ImportError as exc:
        raise ImportError("viewer export requires Plotly; install requirements-viewer.txt") from exc
    payload["renderer"] = {"name": "Plotly", "python_version": plotly.__version__,
                           "assets": "Embedded JavaScript; no remote assets or requests required."}
    document = (_HTML.replace("__PLOTLY_JS__", get_plotlyjs().replace("</script", "<\\/script"), 1)
                .replace("__KIRI_DATA__", _json_for_html(payload), 1))
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", suffix=".html", prefix=".kiri-viewer-",
                                     encoding="utf-8", dir=output.parent, delete=False) as temporary:
        staged = Path(temporary.name)
        try:
            temporary.write(document)
        except BaseException:
            staged.unlink(missing_ok=True)
            raise
    try:
        os.link(staged, output)
    finally:
        staged.unlink(missing_ok=True)
    return {"output": str(output.resolve()), "size_bytes": output.stat().st_size,
            "sha256": _sha256(output), "source_period": payload["source_period"],
            "metric_count": len(payload["metric_order"]), "metric_groups": payload["metric_groups"],
            "renderer": payload["renderer"],
            "products": [{"tile_id": p["tile_id"], "display": p["display"],
                          "source_manifest_sha256": p["source_manifest_sha256"],
                          "source_npz_sha256": p["source_npz_sha256"],
                          "terrain_source": p["terrain_source"]} for p in payload["products"]]}


_HTML = r'''<!doctype html>
<html lang="ja"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Kiri — 山の雲量と地形をみる</title>
<style>
:root{color-scheme:light;--ink:#163630;--muted:#536c66;--line:#d6e2dd;--paper:#f3f7f4;--accent:#176e64}
*{box-sizing:border-box}body{margin:0;background:var(--paper);color:var(--ink);font:15px/1.6 system-ui,-apple-system,"Noto Sans CJK JP","Hiragino Kaku Gothic ProN","Yu Gothic","Segoe UI",sans-serif}
main{max-width:1450px;margin:auto;padding:26px 28px 44px}h1,h2,p{margin:0}header{display:flex;gap:18px;justify-content:space-between;align-items:flex-start;margin-bottom:22px}
h1{font-size:29px;letter-spacing:.01em;line-height:1.3}h2{font-size:17px}header p{margin-top:9px;color:var(--muted);max-width:950px}.badge{white-space:nowrap;background:#e3eee7;border:1px solid #bfd4c8;border-radius:20px;padding:5px 13px;font-size:12px}
.controls{display:grid;grid-template-columns:1.1fr 1.4fr auto 1fr;gap:17px;align-items:end;padding:18px;background:#fff;border:1px solid var(--line);border-radius:14px}
label{font-size:12px;font-weight:650;display:block}select{display:block;width:100%;margin-top:5px;padding:10px 12px;border:1px solid #b9cec4;border-radius:8px;background:#fff;color:var(--ink);font:inherit;min-height:44px}
.checkbox{display:flex;align-items:center;gap:7px;min-height:44px;font-size:14px;white-space:nowrap}input[type=checkbox]{accent-color:var(--accent);width:18px;height:18px}
input[type=range]{width:100%;accent-color:var(--accent);margin:12px 0 6px}.range-label{display:flex;justify-content:space-between;gap:8px}
.summary{display:flex;gap:8px 22px;flex-wrap:wrap;margin:14px 2px;color:var(--muted);font-size:12px}.summary strong{color:var(--ink);font-weight:650}
.plots{display:grid;grid-template-columns:1fr 1.2fr;gap:18px}.panel{background:#fff;border:1px solid var(--line);border-radius:14px;overflow:hidden}.panelhead{padding:15px 19px 2px}.panelhead p{font-size:12px;color:var(--muted);margin-top:3px}.chart{height:450px;min-width:0}.status{min-height:24px;font-size:12px;color:var(--muted);margin:8px 2px}
.details-grid{display:grid;grid-template-columns:1fr 1.2fr;gap:18px;margin-top:8px}.point{padding:20px}.point h2{margin-bottom:10px}.point-name{font-size:13px;color:var(--muted);margin-bottom:12px}
.point-values{display:grid;grid-template-columns:1fr 1fr;gap:12px}.readout{background:#f4f8f5;padding:10px 12px;border-radius:8px}.readout .label{font-size:11px;color:var(--muted)}.readout .value{font-size:21px;font-weight:650;line-height:1.5;overflow-wrap:anywhere}.readout.full{grid-column:1/-1}.readout.full .value{font-size:25px}
.small{font-size:12px;color:var(--muted)}button{background:var(--accent);color:#fff;border:0;border-radius:8px;padding:10px 15px;cursor:pointer;font:inherit;font-size:13px;margin-top:14px;min-height:42px}button:focus-visible,select:focus-visible,input:focus-visible{outline:3px solid #53a694;outline-offset:3px}
#season-chart{height:300px}.definitions{margin-top:18px;padding:17px 20px;background:#fff;border:1px solid var(--line);border-radius:14px}.definitions p{font-size:13px;margin-top:8px}.definitions summary{cursor:pointer;font-size:13px;font-weight:650}.definitions pre{white-space:pre-wrap;overflow-wrap:anywhere;font-size:11px;background:#f4f8f5;padding:12px}
.meaning{margin:2px 0 15px;font-size:13px;color:var(--muted)}.error{color:#a23823}
@media(max-width:900px){main{padding:20px 15px 32px}.controls{grid-template-columns:1fr 1fr}.plots,.details-grid{grid-template-columns:1fr}.chart{height:410px}header{gap:8px}h1{font-size:25px}}
@media(max-width:480px){main{padding:16px 10px 24px}.controls{gap:12px;padding:13px;grid-template-columns:1fr}.controls .checkbox{min-height:30px}.range-label{font-size:12px}.badge{font-size:10px;padding:4px 9px}.chart{height:355px}.point{padding:15px}.panelhead{padding:13px 14px 0}.summary{gap:5px 12px}.point-values{gap:8px}.readout{padding:9px 10px}.readout .value{font-size:18px}#season-chart{height:280px}header p{font-size:13px}}
</style></head><body><main>
<header><div><h1>Kiri <span id="viewer-title" style="font-weight:400">| 山の雲量と地形をみる</span></h1>
<p id="viewer-intro">山の表面に選んだ指標を重ねます。雲量の季節変化と、傾斜・方位・周囲に対する高低を、同じ地点で確かめられます。</p></div><span class="badge">研究試作</span></header>
<section class="controls" aria-label="表示条件">
<label>地域<select id="tile-select"></select></label>
<label>色で表示する指標<select id="metric-select"></select></label>
<label class="checkbox"><input id="mountains-only" type="checkbox" checked>山岳域を色で表示</label>
<label><span class="range-label"><span>立体地形の垂直誇張</span><output id="vertical-value">2.0 倍</output></span><input id="vertical-scale" type="range" min="1" max="10" value="2" step="0.5"></label>
</section>
<div class="summary"><span>雲量の対象期間 <strong id="period"></strong></span><span>雲量の評価面 <strong>DSM 表面 + 0 m</strong></span><span>元の大気格子 <strong>0.25°</strong></span><span id="display-info"></span></div>
<p class="meaning" id="metric-meaning"></p>
<div class="plots">
<section class="panel"><div class="panelhead"><h2>平面図</h2><p>点を押すと、元の画素中心の値が下に表示されます。</p></div><div id="map-chart" class="chart" aria-label="選択した山岳指標の平面図"></div></section>
<section class="panel"><div class="panelhead"><h2>立体地形</h2><p>ドラッグで回転。高さは DSM、色は選択した指標です。</p></div><div id="terrain-chart" class="chart" aria-label="DSM立体地形"></div></section>
</div><p class="status" id="status" role="status" aria-live="polite">描画を準備しています。</p>
<div class="details-grid">
<section class="panel point"><h2>選択した地点</h2><p class="point-name" id="point-location"></p>
<div class="point-values"><div class="readout full"><div class="label" id="point-metric-label"></div><div class="value" id="point-metric-value"></div><div class="small" id="point-metric-note"></div></div>
<div class="readout"><div class="label">DSM の高度</div><div class="value" id="point-height"></div></div><div class="readout"><div class="label">山岳区分（Kapos）</div><div class="value" id="point-class"></div></div></div>
<p class="small" id="point-pixel" style="margin-top:10px"></p><button id="download-point" type="button">この地点の値を保存</button></section>
<section class="panel"><div class="panelhead"><h2>この地点の月別モデル雲量</h2><p>12 か月の標本平均。線は月の順序を示します。</p></div><div id="season-chart" aria-label="選択した地点の月別モデル雲量"></div></section>
</div>
<details class="definitions"><summary>データの条件と出典</summary>
<p>雲量は 0–1 のモデル診断値です。地上で観測された霧の確率、水量、濃さ、持続時間を表していません。立体表示は植生や構造物を含む DSM の地形で、霧の厚み・体積ではありません。</p>
<p>雲量は各年各月 4 日、各日 8 UTC 時刻の疎な標本です。年間値は月別平均を非うるう年の月日数で加重します。昼・夜の集計方法は製品の定義と出典に記録されています。地形指標は静的な地形の記述であり、この期間の時系列平均ではありません。</p>
<p>同じ指標の色の尺度は地域の切替で共通です。雲量は月の切替でも共通、夜−昼の差と相対高度は 0 を中心に表示します。方位の北 0° と 360° は同じ色です。支持割合や 0/1 の条件は、霧の確率やモデル精度を示しません。</p>
<p>立体面の方位は代表方向、地形区分は代表区分で表示します。支持 flag は間の全画素が条件を満たす場合に 1 とします。正確な地点の値は、平面図で選んで確認できます。灰色は色の対象外・欠測・代表方向が定まらない面です。</p>
<p id="sampling-note"></p><p>平面・立体の東西／南北座標は、表示域の中心を原点とする局所距離（km、球面近似）です。立体の高度軸は km で、垂直誇張は表示された倍率です。</p>
<p>海や欠測を越える面は作りません。元の地形が連続していても、表示の間引きにより細い地形・小さい島・最高点が省略されることがあります。精密な値の取得には元のラスターを用いてください。</p>
<pre id="provenance"></pre></details>
</main><script id="kiri-data" type="application/json">__KIRI_DATA__</script>
<script>__PLOTLY_JS__</script>
<script>
(function(){
"use strict";
const DATA=JSON.parse(document.getElementById("kiri-data").textContent);
const el=id=>document.getElementById(id);
const fontFamily=getComputedStyle(document.body).fontFamily;
const tileSelect=el("tile-select"), metricSelect=el("metric-select");
const config={responsive:true,displaylogo:false,scrollZoom:false,modeBarButtonsToRemove:["select2d","lasso2d"]};
let selected=0,rendering=false,requested=false,renderVersion=0,lastCameraView="";
const mobileLayout=window.matchMedia("(max-width:500px)");
const MONTHS=Array.from({length:12},(_,i)=>"monthly_model_cloud_fraction_"+String(i+1).padStart(2,"0"));
const titles={
annual_model_cloud_fraction:"年間平均のモデル雲量",day_model_cloud_fraction:"昼の平均モデル雲量",
night_model_cloud_fraction:"夜の平均モデル雲量",night_minus_day_model_cloud_fraction:"夜 − 昼のモデル雲量",
monthly_range_model_cloud_fraction:"月別の最大 − 最小",dry_weighted_model_cloud_fraction:"少降水時の雲量の寄与",
lowest_level_substitution_share:"最下層の値を代用した割合",dsm_height_m:"DSM の高度",mountain_class:"山岳区分（Kapos）"};
MONTHS.forEach((key,i)=>titles[key]=(i+1)+"月の平均モデル雲量");
DATA.metric_order.forEach(key=>{if(!titles[key])titles[key]=DATA.products[0].definitions[key].display_name_ja;});
function product(){return DATA.products[Number(tileSelect.value)];}
function finite(value){return typeof value==="number"&&Number.isFinite(value);}
function show(value,digits=6){return finite(value)?value.toFixed(digits):"欠測";}
function colour(key){
  const style=DATA.metric_styles[key];
  return Object.assign({},style,{min:style.limits[0],max:style.limits[1]});
}
function faceColour(value,style){
  const fraction=Math.max(0,Math.min(1,(value-style.min)/(style.max-style.min))),scale=style.scale;
  let i=1;while(i<scale.length-1&&fraction>scale[i][0])i++;
  const a=scale[i-1],b=scale[i],amount=b[0]===a[0]?0:(fraction-a[0])/(b[0]-a[0]);
  const rgb=hex=>[1,3,5].map(start=>parseInt(hex.slice(start,start+2),16));
  const left=rgb(a[1]),right=rgb(b[1]);
  return "rgb("+left.map((v,j)=>Math.round(v+amount*(right[j]-v))).join(",")+")";
}
function meaning(key){
  if(key==="night_minus_day_model_cloud_fraction")return "夜の年間集計 − 昼の年間集計。正は夜、負は昼のモデル雲量が高いことを示します。";
  if(key==="lowest_level_substitution_share")return "高度が最下モデル面以下となり、その値を代用した割合です。観測の信頼度を示すものではありません。";
  if(key==="dry_weighted_model_cloud_fraction")return "降水量が 0.1 mm/h 未満の標本の雲量を、全有効標本数で割った寄与です。";
  if(key==="dsm_height_m")return "植生や構造物を含む DSM の高度（m）。立体の形と同じ元データです。";
  if(key==="mountain_class")return "元製品の Kapos 区分 1–6。0 は対象内の非山岳です。";
  if(key==="monthly_range_model_cloud_fraction")return "12 か月のモデル雲量平均の最大 − 最小。推定誤差や信頼区間ではありません。";
  if(key==="slope_deg")return "静的な地形指標：DSM 表面の傾斜（度）。中心と東西南北の近傍が有効な地点で計算しています。";
  if(key==="aspect_deg")return "静的な地形指標：斜面が下る方向。北 0°、東 90°、南 180°、西 270°。平坦面や近傍が不足する地点は欠測です。";
  if(key==="terrain_position_class"){
    const definition=product().terrain_source.metadata.terrain_definition;
    return "静的な地形指標：周辺 "+definition.classification_radius_m+" m に対して、1＝低い、2＝中間、3＝高い場所。標準化TPIの境界は ±"+definition.classification_z_threshold+"。Kaposの山岳区分とは別の分類です。";
  }
  if(key.startsWith("tpi_z_"))return "静的な地形指標：周囲の平均からの相対高度を、同じ近傍の高度標準偏差で割った値。正は周囲より高く、負は低い場所です。";
  if(key.startsWith("tpi_"))return "静的な地形指標：中心のDSM高度 − 周囲の面積加重平均高度（m）。正は周囲より高く、負は低い場所です。";
  if(key.startsWith("neighbourhood_sd_"))return "静的な地形指標：周囲の高度のばらつき（標準偏差、m）。中心画素は除き、計算に必要な近傍が不足する地点は欠測です。";
  if(key.startsWith("neighbourhood_coverage_"))return "計算支持：円形の近傍に含まれる全画素のうち、有効なDSM高度がある割合。霧の発生確率やモデル精度とは別の値です。";
  if(key==="gradient_supported")return "計算支持：中心と東西南北の4近傍が有効で勾配を計算できる地点は 1、それ以外は 0。";
  if(key.startsWith("tile_window_complete_"))return "計算支持：指定半径の近傍全体がタイル内に収まる地点は 1、それ以外は 0。近傍のDSM欠測がないことまでは意味しません。";
  if(key==="mountain_common_mask")return "対象範囲：山岳に分類され、比較する雲量指標がすべて有効な地点は 1、それ以外は 0。地形の近傍支持は別に確認します。";
  if(key==="terrain_analysis_mask")return "対象範囲：山岳・雲量の共通対象のうち、勾配と両半径の標準化TPIを計算でき、地形比較に含めた地点は 1、それ以外は 0。";
  return "モデル雲量（0–1）を山の表面の高さで評価した値です。地上の霧発生確率として校正していません。";
}
function pointRecord(){
  const p=product(),v={};DATA.metric_order.forEach(key=>v[key]=p.values[key][selected]);
  return {tile_id:p.tile_id,label:p.label,row:p.row[selected],col:p.col[selected],longitude:p.lon[selected],
    latitude:p.lat[selected],dsm_height_m:p.height_m[selected],source_period:DATA.source_period,
    source_period_scope:DATA.source_period_scope,values:v,definitions:p.definitions,metadata:p.metadata,
    metadata_scope:p.metadata_scope,indicator_sources:p.indicator_sources,terrain_source:p.terrain_source,
    source_manifest_sha256:p.source_manifest_sha256,
    source_npz_sha256:p.source_npz_sha256,selection:"Actual source pixel centre retained by display decimation."};
}
function marker2d(){
  const p=product();return {type:"scattergl",mode:"markers",x:[p.x_km[selected]],y:[p.y_km[selected]],
    marker:{size:12,color:"#fff",line:{width:2,color:"#142f2a"}},hoverinfo:"skip",showlegend:false};
}
function marker3d(){
  const p=product();return {type:"scatter3d",mode:"markers",x:[p.x_km[selected]],y:[p.y_km[selected]],
    z:[p.height_m[selected]/1000],marker:{size:4,color:"#fff",line:{width:2,color:"#142f2a"}},
    hoverinfo:"skip",showlegend:false};
}
async function pointPanel(){
  const p=product(),key=metricSelect.value,style=DATA.metric_styles[key],value=p.values[key][selected];
  el("point-location").textContent=p.lon[selected].toFixed(6)+"°E / "+p.lat[selected].toFixed(6)+"°N";
  el("point-metric-label").textContent=titles[key]+(style.unit==="1"?"":" ("+(style.unit==="deg"?"°":style.unit)+")");
  el("point-metric-value").textContent=show(value,style.digits);
  const category=finite(value)&&style.ticks?style.tick_labels[style.ticks.indexOf(value)]:"";
  el("point-metric-note").textContent=(!finite(value)?"この地点では指標を計算できません。":category?category+" · ":"")+
    (p.definitions[key].input_time_support==="static_terrain"?"静的な地形・対象範囲":"疎な時点標本からの診断値");
  el("point-height").textContent=show(p.height_m[selected],1)+" m";
  el("point-class").textContent=p.mountain_class[selected]?"K"+p.mountain_class[selected]:"非山岳";
  el("point-pixel").textContent="元ラスターの行 "+p.row[selected]+" / 列 "+p.col[selected]+"（0 始まり）";
  document.body.dataset.viewerSourceRow=String(p.row[selected]);
  document.body.dataset.viewerSourceCol=String(p.col[selected]);
  const monthly=MONTHS.map(key=>p.values[key][selected]);
  await Plotly.react("season-chart",[{type:"scatter",mode:"lines+markers",x:Array.from({length:12},(_,i)=>i+1),
    y:monthly,connectgaps:false,line:{color:"#176e64",width:2},marker:{size:6},
    hovertemplate:"%{x}月<br>モデル雲量 %{y:.6f}<extra></extra>"}],
    {margin:{l:56,r:25,t:14,b:45},paper_bgcolor:"#fff",plot_bgcolor:"#fff",
    xaxis:{title:{text:"月"},tickmode:"linear",dtick:1,range:[.5,12.5]},
    yaxis:{title:{text:"モデル雲量"},range:DATA.colour_limits.cloud,gridcolor:"#e8eeeb"},font:{family:fontFamily,color:"#163630",size:11},
    showlegend:false},config);
}
async function selectPoint(vertex){
  if(!Number.isInteger(vertex)||vertex<0||vertex>=product().row.length)return;
  selected=vertex;
  const m2=marker2d(),m3=marker3d();
  await Promise.all([Plotly.restyle("map-chart",{x:m2.x.map(x=>[x]),y:m2.y.map(y=>[y])},[2]),
    Plotly.restyle("terrain-chart",{x:m3.x.map(x=>[x]),y:m3.y.map(y=>[y]),z:m3.z.map(z=>[z])},[2]),pointPanel()]);
}
function handleClick(event){
  if(!event.points||!event.points.length)return;
  const datum=event.points[0].customdata;
  const vertex=Array.isArray(datum)?datum[0]:datum;
  if(Number.isInteger(vertex))selectPoint(vertex);
}
async function draw(){
  const p=product(),key=metricSelect.value,only=el("mountains-only").checked,c=colour(key);
  const exag=Number(el("vertical-scale").value);
  el("vertical-value").textContent=exag.toFixed(1)+" 倍";
  el("display-info").textContent="表示："+p.display.stride_pixels+" 画素間隔・"+p.display.vertex_count.toLocaleString()+" 地点";
  el("metric-meaning").textContent=meaning(key);
  el("sampling-note").textContent="元格子は "+p.display.source_spacing_arcsec[0].toFixed(2)+" 秒角。表示は "+
    p.display.sample_spacing_arcsec[0].toFixed(2)+" 秒角間隔の元画素中心を選び、平均化していません。";
  el("provenance").textContent=JSON.stringify({tile:p.tile_id,source_period:DATA.source_period,
    origin_lon:p.display.origin_lon,origin_lat:p.display.origin_lat,source_grid:p.source_grid,
    source_manifest_sha256:p.source_manifest_sha256,source_npz_sha256:p.source_npz_sha256,
    cloud_source_metadata:p.metadata,selected_indicator:p.definitions[key],terrain_source:p.terrain_source,
    display:p.display},null,2);
  const colorIndices=[],greyIndices=[];
  for(let v=0;v<p.row.length;v++)((!only||p.mountain_class[v]>0)&&finite(p.values[key][v])?colorIndices:greyIndices).push(v);
  const hover=v=>[v,p.lon[v],p.lat[v],p.height_m[v],p.values[key][v]];
  const markerSize=Math.max(3,Math.min(7,430/Math.max.apply(null,p.display.sample_grid_shape)));
  const trace=(ids,grey)=>({type:"scattergl",mode:"markers",x:ids.map(v=>p.x_km[v]),y:ids.map(v=>p.y_km[v]),
    customdata:ids.map(hover),marker:grey?{size:markerSize,color:"#c7d2cc"}:
      {size:markerSize,color:ids.map(v=>p.values[key][v]),colorscale:c.scale,cmin:c.min,cmax:c.max,
       showscale:true,colorbar:Object.assign({title:{text:c.title},thickness:12,len:.85,tickfont:{size:10}},
         c.ticks?{tickmode:"array",tickvals:c.ticks,ticktext:c.tick_labels}:{})},
    hovertemplate:"%{customdata[1]:.5f}°E / %{customdata[2]:.5f}°N<br>DSM %{customdata[3]:.1f} m"+
      (grey?"<br>色の対象外または指標欠測":"<br>値 %{customdata[4]:."+c.digits+"f}"+(c.unit==="1"?"":" "+c.unit))+"<extra></extra>",showlegend:false});
  const common={paper_bgcolor:"#fff",plot_bgcolor:"#fff",font:{family:fontFamily,color:"#163630",size:11},
    margin:{l:48,r:48,t:12,b:44},showlegend:false,uirevision:p.tile_id};
  const mapLayout=Object.assign({},common,{xaxis:{title:{text:"東西 (km)"},zeroline:false},
    yaxis:{title:{text:"南北 (km)"},scaleanchor:"x",scaleratio:1,zeroline:false},hovermode:"closest"});
  const bad=new Set(p.invalid_cells[key]),fg={i:[],j:[],k:[]},bg={i:[],j:[],k:[]},faceIds=[];
  const faceValues=p.face_values[key];
  p.cells.forEach((cell,index)=>{
    [[cell[0],cell[2],cell[1]],[cell[1],cell[2],cell[3]]].forEach((triangle,half)=>{
      const faceId=index*2+half;
      const valid=(!only||cell[4])&&!bad.has(index)&&(!faceValues||finite(faceValues[faceId]));
      const target=valid?fg:bg;
      target.i.push(triangle[0]);target.j.push(triangle[1]);target.k.push(triangle[2]);
      if(valid)faceIds.push(faceId);
    });
  });
  const baseMesh={type:"mesh3d",x:p.x_km,y:p.y_km,z:p.height_m.map(z=>z/1000),flatshading:false,
    lighting:{ambient:.8,diffuse:.55,specular:.1},lightposition:{x:100,y:200,z:300},showlegend:false};
  // Empty face arrays can trigger automatic triangulation. Hide empty meshes.
  const greyMesh=Object.assign({},baseMesh,bg,{color:"#c7d2cc",hoverinfo:"skip",showscale:false,visible:bg.i.length>0});
  const surfaceColour=faceValues?{facecolor:faceIds.map(i=>faceColour(faceValues[i],c))}:
    {intensity:p.values[key],intensitymode:"vertex",colorscale:c.scale,cmin:c.min,cmax:c.max};
  const colourMesh=Object.assign({},baseMesh,fg,surfaceColour,{showscale:false,visible:fg.i.length>0,
    customdata:p.row.map((_,v)=>hover(v)),
    hovertemplate:"%{customdata[1]:.5f}°E / %{customdata[2]:.5f}°N<br>DSM %{customdata[3]:.1f} m<br>値 %{customdata[4]:."+c.digits+"f}"+(c.unit==="1"?"":" "+c.unit)+"<extra></extra>"});
  const spanX=Math.max.apply(null,p.x_km)-Math.min.apply(null,p.x_km);
  const spanY=Math.max.apply(null,p.y_km)-Math.min.apply(null,p.y_km);
  const zmin=Math.min(0,Math.min.apply(null,p.height_m)/1000),zmax=Math.max(.001,Math.max.apply(null,p.height_m)/1000);
  const horizontal=Math.max(spanX,spanY,.001);
  // Move the initial camera closer without altering the physical axis scales.
  // Narrow panels need a little more distance to retain the terrain and axes.
  const narrowPanel=mobileLayout.matches||el("terrain-chart").clientWidth<500;
  const cameraEye=narrowPanel?{x:1.4,y:-1.8,z:1.15}:{x:.9,y:-1.15,z:1};
  const cameraView=p.tile_id+(narrowPanel?"|narrow":"|wide");
  const terrainLayout=Object.assign({},common,{margin:{l:5,r:5,t:0,b:10},scene:{
    xaxis:{title:{text:"東西 (km)"}},yaxis:{title:{text:"南北 (km)"}},
    zaxis:{title:{text:"DSM 高度 (km)"},range:[zmin,zmax]},
    aspectmode:"manual",aspectratio:{x:spanX/horizontal,y:spanY/horizontal,z:(zmax-zmin)/horizontal*exag},
    camera:{eye:cameraEye},uirevision:p.tile_id}});
  await Promise.all([Plotly.react("map-chart",[trace(greyIndices,true),trace(colorIndices,false),marker2d()],mapLayout,config),
    Plotly.react("terrain-chart",[greyMesh,colourMesh,marker3d()],terrainLayout,config),pointPanel()]);
  // Reset only when the tile or panel size class changes; metric changes keep a user's rotation.
  // Plotly can retain an earlier camera across reactive layout changes, so set the new eye explicitly.
  if(cameraView!==lastCameraView){
    await Plotly.relayout("terrain-chart",{"scene.camera.eye":narrowPanel?{x:1.4,y:-1.8,z:1.15}:{x:.9,y:-1.15,z:1}});
    lastCameraView=cameraView;
  }
  el("map-chart").removeAllListeners("plotly_click");el("map-chart").on("plotly_click",handleClick);
  el("terrain-chart").removeAllListeners("plotly_click");el("terrain-chart").on("plotly_click",handleClick);
}
async function render(){
  requested=true;if(rendering)return;rendering=true;
  document.body.dataset.viewerReady="false";el("status").textContent="描画しています。";
  try{
    while(requested){requested=false;await draw();}
    el("status").textContent="平面図の点から地点を選べます。灰色は色の対象外の地形または指標欠測です。";
    document.body.dataset.viewerReady="true";
    document.body.dataset.viewerRenderVersion=String(++renderVersion);
  }catch(error){el("status").textContent="描画できませんでした。WebGL 対応のブラウザで開いてください。 "+error.message;
    el("status").classList.add("error");document.body.dataset.viewerReady="error";
  }finally{rendering=false;}
}
DATA.products.forEach((p,i)=>{const option=document.createElement("option");option.value=i;option.textContent=p.label;tileSelect.appendChild(option);});
if(!DATA.products[0].terrain_source){
  el("viewer-title").textContent="| 山の雲量をみる";
  el("viewer-intro").textContent="山の表面にモデル雲量を重ねます。地点を選び、立体地形を回転しながら、季節や昼夜の違いを確かめられます。";
}
DATA.metric_groups.forEach(group=>{const optgroup=document.createElement("optgroup");optgroup.label=group.label;
  group.metrics.forEach(key=>{const option=document.createElement("option");option.value=key;option.textContent=titles[key];optgroup.appendChild(option);});
  metricSelect.appendChild(optgroup);
});
el("period").textContent=DATA.source_period.start_year+"–"+DATA.source_period.end_year+" 年";
selected=product().initial_vertex;
tileSelect.addEventListener("change",()=>{selected=product().initial_vertex;render();});
metricSelect.addEventListener("change",render);el("mountains-only").addEventListener("change",render);
el("vertical-scale").addEventListener("input",render);
mobileLayout.addEventListener("change",render);
el("download-point").addEventListener("click",()=>{
  const record=pointRecord(),blob=new Blob([JSON.stringify(record,null,2)],{type:"application/json"});
  const url=URL.createObjectURL(blob),link=document.createElement("a");link.href=url;
  link.download="kiri_"+record.tile_id+"_r"+record.row+"_c"+record.col+".json";
  link.click();setTimeout(()=>URL.revokeObjectURL(url),1000);
});
render();
})();
</script></body></html>'''


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--product", action="append", required=True)
    parser.add_argument("--label", action="append", required=True)
    parser.add_argument("--terrain", action="append", help="one terrain analysis directory per product, in the same order")
    parser.add_argument("--output", required=True)
    parser.add_argument("--max-dimension", type=int, default=160)
    args = parser.parse_args()
    receipt = build_viewer(args.product, args.label, args.output, args.max_dimension, terrain_dirs=args.terrain)
    print(json.dumps(receipt, ensure_ascii=False, indent=2, allow_nan=False))
