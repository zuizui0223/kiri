"""Add supported terrain descriptors and descriptive strata to a mountain product."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import tempfile

import numpy as np

from kiri.mountain_terrain import analyze_product, build_terrain_product
from kiri.product_export import _publish_new_directory, export_product


def export_terrain_rasters(output):
    """Add a new rasters/ bundle to a completed terrain analysis directory."""
    output = Path(output)
    with np.load(output / "terrain.npz", allow_pickle=False) as archive:
        terrain = {name: archive[name] for name in archive.files}
    report = json.loads((output / "terrain_report.json").read_text())
    provenance = {
        name: hashlib.sha256((output / name).read_bytes()).hexdigest()
        for name in ("terrain.npz", "terrain_report.json")}
    product, grid = build_terrain_product(terrain, report, provenance)
    return export_product(product, grid, output / "rasters", cog=True)


def run(product, output, *, radii_m=(500, 2000), min_coverage=.9,
        class_radius_m=2000, z_threshold=1.0, cog=False):
    destination = Path(output).resolve()
    if os.path.lexists(destination):
        raise FileExistsError("output already exists: " + str(destination))
    terrain, report, tables = analyze_product(product, radii_m, min_coverage, class_radius_m, z_threshold)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="." + destination.name + ".staging-",
                                     dir=destination.parent) as temporary:
        stage = Path(temporary)
        np.savez_compressed(stage / "terrain.npz", **terrain)
        (stage / "terrain_report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        for name, rows in tables.items():
            with (stage / (name + ".csv")).open("w", newline="") as stream:
                if rows:
                    writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
                    writer.writeheader()
                    writer.writerows(rows)
        raster_count = export_terrain_rasters(stage)["raster_count"] if cog else 0
        # Reuse the same tested no-overwrite publisher as the product exporter.
        _publish_new_directory(stage, destination)
    return {"output": str(destination), "status": report["status"],
            "domain": report["domain"], "matched_status": report["matched_comparison"]["status"],
            "shared_bins": report["matched_comparison"]["shared_bins"], "raster_count": raster_count}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--product", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--radii-m", nargs="+", type=int, default=[500, 2000])
    parser.add_argument("--class-radius-m", type=int, default=2000)
    parser.add_argument("--min-coverage", type=float, default=.9)
    parser.add_argument("--z-threshold", type=float, default=1.0)
    parser.add_argument("--cog", action="store_true", help="write individual terrain/quality COGs in rasters/")
    args = parser.parse_args()
    receipt = run(args.product, args.output, radii_m=args.radii_m, min_coverage=args.min_coverage,
                  class_radius_m=args.class_radius_m, z_threshold=args.z_threshold, cog=args.cog)
    print(json.dumps(receipt, indent=2, allow_nan=False))
