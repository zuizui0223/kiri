"""Publish one completed fog-product summary without overwriting existing work.

Calculation and scientific target validation belong to ``kiri.products``.  This
module preserves its indicator definitions and provenance in NPZ, JSON and
optional single-band COG files.  Exporting does not change validation status.
"""
from __future__ import annotations

import copy
import json
import os
from pathlib import Path
import re
import tempfile

import numpy as np


_INDICATOR_ID = re.compile(r"^[A-Za-z][A-Za-z0-9_]*$")


def validate_grid(grid):
    """Return a JSON-safe grid with a finite, invertible pixel-area transform.

    Transform order is ``(a, b, c, d, e, f)``: native coordinates at pixel
    column/row ``(u, v)`` are ``(a*u + b*v + c, d*u + e*v + f)``.
    The first exporter supports the project's geographic EPSG:4326 grids.
    """
    if not isinstance(grid, dict):
        raise ValueError("grid must be an object")
    shape = grid.get("shape")
    if (not isinstance(shape, (list, tuple)) or len(shape) != 2
            or any(not isinstance(n, (int, np.integer)) or isinstance(n, (bool, np.bool_))
                   or n < 1 for n in shape)):
        raise ValueError("grid.shape must contain two positive integers")
    crs = grid.get("crs")
    if crs != "EPSG:4326":
        raise ValueError("product export currently requires grid.crs='EPSG:4326'")
    transform = grid.get("transform")
    try:
        tr = np.asarray(transform, dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError("grid.transform must contain six finite numbers") from exc
    if tr.shape != (6,) or not np.isfinite(tr).all():
        raise ValueError("grid.transform must contain six finite numbers")
    a, b, c, d, e, f = tr
    with np.errstate(over="ignore", invalid="ignore", under="ignore"):
        determinant = a * e - b * d
        corners = np.array([[0, 0], [shape[1], 0], [0, shape[0]],
                            [shape[1], shape[0]]], dtype=float)
        x = a * corners[:, 0] + b * corners[:, 1] + c
        y = d * corners[:, 0] + e * corners[:, 1] + f
    if not np.isfinite(determinant) or determinant == 0:
        raise ValueError("grid.transform must be invertible")
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("grid coordinates are not finite")
    return {"shape": [int(n) for n in shape], "crs": crs,
            "transform": tr.tolist(), "pixel_registration": "area"}


def _validated_product(product, grid):
    if not isinstance(product, dict) or not isinstance(product.get("layers"), dict):
        raise ValueError("product must contain layers and a manifest")
    manifest = product.get("manifest")
    if not isinstance(manifest, dict) or not isinstance(manifest.get("metadata"), dict):
        raise ValueError("product manifest must contain metadata")
    indicators = manifest.get("indicators")
    if not isinstance(indicators, list) or not indicators:
        raise ValueError("product manifest must contain indicator definitions")
    ids = []
    for indicator in indicators:
        if not isinstance(indicator, dict):
            raise ValueError("each indicator must be an object")
        name = indicator.get("id")
        if not isinstance(name, str) or not _INDICATOR_ID.fullmatch(name):
            raise ValueError("indicator IDs must be safe file and array names")
        if name in ids:
            raise ValueError("duplicate indicator ID: " + name)
        for key in ("unit", "display_name_ja", "description"):
            if not isinstance(indicator.get(key), str) or not indicator[key].strip():
                raise ValueError(f"indicator {name} needs nonempty {key}")
        ids.append(name)
    if set(ids) != set(product["layers"]):
        raise ValueError("manifest indicators and layer names must match exactly")
    layers = {}
    for name in ids:
        if np.ma.isMaskedArray(product["layers"][name]):
            raise ValueError("masked indicator arrays must be converted to explicit NaN: " + name)
        try:
            values = np.asarray(product["layers"][name], dtype=float)
        except (ValueError, TypeError) as exc:
            raise ValueError("nonnumeric indicator: " + name) from exc
        if values.shape != tuple(grid["shape"]):
            raise ValueError("grid/layer shape mismatch for " + name)
        if np.isinf(values).any():
            raise ValueError("infinite values in " + name)
        layers[name] = values
    # Reject NaN/Infinity or numpy objects in provenance before writing files.
    try:
        json.dumps(manifest, allow_nan=False)
    except (ValueError, TypeError) as exc:
        raise ValueError("product manifest must be finite, JSON-safe data") from exc
    return layers, copy.deepcopy(manifest)


def _point_rows(points, layers, metadata, grid):
    a, b, c, d, e, f = grid["transform"]
    rows = []
    for point in points:
        if (not isinstance(point, (list, tuple)) or len(point) != 2
                or any(not isinstance(n, (int, np.integer)) or isinstance(n, (bool, np.bool_))
                       for n in point)):
            raise ValueError("points must be (row, col) integer pairs")
        row, col = (int(n) for n in point)
        if not (0 <= row < grid["shape"][0] and 0 <= col < grid["shape"][1]):
            raise ValueError(f"point ({row}, {col}) is outside the grid")
        u, v = col + 0.5, row + 0.5
        values = {name: float(data[row, col]) if np.isfinite(data[row, col]) else None
                  for name, data in layers.items()}
        item = {"row": row, "col": col, "x": a * u + b * v + c,
                "y": d * u + e * v + f, "crs": grid["crs"], "values": values}
        for key in ("quantity_kind", "target_definition", "terrain_kind", "height_reference",
                    "height_m", "vertical_datum", "period_start", "period_end", "status"):
            if key in metadata:
                item[key] = copy.deepcopy(metadata[key])
        rows.append(item)
    return rows


def _json_file(path, payload):
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False)
                    + "\n", encoding="utf-8")


def _tag_value(value):
    return value if isinstance(value, str) else json.dumps(value, ensure_ascii=False,
                                                          sort_keys=True, allow_nan=False)


def _write_cogs(stage, layers, manifest, grid):
    # Base NPZ/JSON export does not require the geospatial dependencies.
    try:
        import rasterio
        from affine import Affine
        from rasterio.shutil import copy as cog_copy
    except ImportError as exc:
        raise ImportError("COG export requires rasterio and affine") from exc

    transform = Affine(*grid["transform"])
    tags = {key: _tag_value(value) for key, value in manifest["metadata"].items()}
    interpretations = {key: value for key, value in manifest.items()
                       if key.endswith("_interpretation") and isinstance(value, str)}
    tags.update(interpretations)
    rasters = {}
    for indicator in manifest["indicators"]:
        name = indicator["id"]
        with np.errstate(over="ignore", invalid="ignore"):
            values = layers[name].astype("float32")
        if np.isinf(values).any():
            raise ValueError("indicator cannot be represented as float32: " + name)
        source = stage / ("_" + name + "_source.tif")
        destination = stage / (name + ".tif")
        with rasterio.open(source, "w", driver="GTiff", width=grid["shape"][1],
                           height=grid["shape"][0], count=1, dtype="float32",
                           crs=grid["crs"], transform=transform, nodata=np.nan,
                           tiled=True, blockxsize=256, blockysize=256,
                           compress="DEFLATE") as dataset:
            dataset.write(values, 1)
            dataset.set_band_description(1, name)
            dataset.set_band_unit(1, indicator["unit"])
            dataset.update_tags(**tags, indicator_id=name, AREA_OR_POINT="Area")
            dataset.update_tags(1, **{key: _tag_value(value) for key, value in indicator.items()})
        cog_copy(source, destination, driver="COG", compress="DEFLATE",
                 blocksize=256, overview_resampling="NEAREST")
        source.unlink()
        with rasterio.open(destination) as dataset:
            if (dataset.count != 1 or dataset.shape != tuple(grid["shape"])
                    or dataset.transform != transform
                    or dataset.crs != rasterio.crs.CRS.from_string(grid["crs"])
                    or dataset.tags(ns="IMAGE_STRUCTURE").get("LAYOUT") != "COG"
                    or dataset.descriptions != (name,)
                    or dataset.units != (indicator["unit"],)):
                raise RuntimeError("COG metadata verification failed for " + name)
            for key in ("status", "quantity_kind", "validation_scope", "native_support",
                        *interpretations):
                if key in tags and dataset.tags().get(key) != tags[key]:
                    raise RuntimeError("COG provenance verification failed for " + name)
        rasters[name] = {"href": destination.name,
                         "media_type": "image/tiff; application=geotiff; profile=cloud-optimized",
                         "unit": indicator["unit"], "nodata": "NaN", "dtype": "float32"}
    return rasters


def _publish_new_directory(source, destination):
    """Serialize this exporter's publishers, then rename the completed bundle.

    The lock makes concurrent calls through this exporter mutually exclusive.
    Recheck the destination immediately before publication so an output created
    while the bundle was being prepared is preserved.
    """
    lock = destination.parent / ("." + destination.name + ".publish.lock")
    descriptor = os.open(lock, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        if os.path.lexists(destination):
            raise FileExistsError("output already exists: " + str(destination))
        os.rename(source, destination)
    finally:
        os.close(descriptor)
        lock.unlink()


def export_product(product, grid, out, *, points=(), cog=False):
    """Export a completed product to a new directory, or leave no output.

    ``product`` is the result of ``ProductAccumulator.finish()``.  Indicator
    filenames and units are read from its manifest; no metric IDs are assumed.
    Pixel selections use zero-based ``(row, col)`` indices.
    """
    grid = validate_grid(grid)
    layers, manifest = _validated_product(product, grid)
    point_rows = _point_rows(points, layers, manifest["metadata"], grid)
    destination = Path(os.path.abspath(os.fspath(out)))
    if os.path.lexists(destination):
        raise FileExistsError("output already exists: " + str(destination))
    destination.parent.mkdir(parents=True, exist_ok=True)
    manifest["grid"] = grid
    manifest["assets"] = {
        "summary": {"href": "summary.npz", "media_type": "application/x-npz"},
        "points": {"href": "points.json", "media_type": "application/json"},
        "rasters": {},
    }
    with tempfile.TemporaryDirectory(prefix="." + destination.name + ".staging-",
                                     dir=destination.parent) as temporary:
        stage = Path(temporary)
        np.savez_compressed(stage / "summary.npz", **layers)
        _json_file(stage / "points.json", {"metadata": manifest["metadata"], "grid": grid,
                                          "indicators": manifest["indicators"],
                                          "points": point_rows})
        if cog:
            manifest["assets"]["rasters"] = _write_cogs(stage, layers, manifest, grid)
        _json_file(stage / "manifest.json", manifest)
        _publish_new_directory(stage, destination)
    return {"directory": str(destination), "manifest": str(destination / "manifest.json"),
            "summary": str(destination / "summary.npz"),
            "points": str(destination / "points.json"),
            "raster_count": len(manifest["assets"]["rasters"])}
