"""Rebuild the two frozen real-data products and their offline viewer."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from kiri.mci_sampling_audit import audit_mci_sampling
from scripts.export_sampled_cloud_product import run as export_product
from scripts.build_mountain_viewer import build_viewer


SOURCE_RUN = 49179663232
SOURCE_COMMIT = "dd9cbd4d9b1d86d2d524bcd719915fb195a09e64"
TILES = (
    ("N38E138", "佐渡北部を含むタイル", 16703333561, "mci-tile-138_38"),
    ("N30E130", "屋久島を含むタイル", 16704485815, "mci-tile-130_30"),
)


def run(source, run_metadata, output):
    source, output = Path(source), Path(output)
    run_info = json.loads(Path(run_metadata).read_text())
    if run_info.get("id") != SOURCE_RUN or run_info.get("head_sha") != SOURCE_COMMIT:
        raise ValueError("source run identity differs from the frozen pilot")
    if run_info.get("status") != "completed" or run_info.get("conclusion") != "success":
        raise ValueError("source run must have completed successfully")
    if output.exists():
        raise FileExistsError("output already exists: " + str(output))
    audit = audit_mci_sampling(source, 2011, 2020)
    paths = {}
    for tile, _, _, _ in TILES:
        matches = list(source.rglob(tile + "_mci_v1_pilot.tif"))
        if len(matches) != 1:
            raise ValueError("expected one source raster for " + tile)
        paths[tile] = matches[0]
    output.mkdir(parents=True)
    audit_path = output / "sampling_audit.json"
    audit_path.write_text(json.dumps(audit, indent=2, allow_nan=False))
    products, labels = [], []
    for tile, label, artifact_id, artifact_name in TILES:
        provenance = {
            "source_run_id": SOURCE_RUN, "source_commit": SOURCE_COMMIT,
            "source_run_url": f"https://github.com/zuizui0223/kiri/actions/runs/{SOURCE_RUN}",
            "source_artifact_id": artifact_id, "source_artifact_name": artifact_name,
            "tile_id": tile, "tile_is_not_an_island_boundary": True,
        }
        provenance_path = output / (tile + "_provenance.json")
        provenance_path.write_text(json.dumps(provenance, indent=2))
        destination = output / tile
        export_product(paths[tile], audit_path, provenance_path, destination, cog=False)
        products.append(destination)
        labels.append(label)
    viewer = build_viewer(products, labels, output / "viewer.html", max_dimension=160)
    receipt = {
        "source_run_id": SOURCE_RUN, "source_commit": SOURCE_COMMIT,
        "sampling_audit": str(audit_path), "viewer": viewer,
    }
    (output / "build_receipt.json").write_text(json.dumps(receipt, indent=2, allow_nan=False))
    return receipt


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True)
    parser.add_argument("--run-metadata", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    print(json.dumps(run(args.source, args.run_metadata, args.output), indent=2, allow_nan=False))
