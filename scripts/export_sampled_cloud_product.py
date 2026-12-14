#!/usr/bin/env python3
"""Export the MCI pilot's sampled diagnostics without interval assumptions."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from kiri.product_export import export_product
from kiri.sampled_cloud_products import build_sampled_cloud_product


def _reject_constant(value):
    raise ValueError("non-finite JSON number: " + value)


def _load_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"), parse_constant=_reject_constant)


def run(source, sampling_audit, provenance, output, *, cog=False, points=None):
    """Build from JSON audit/provenance files and publish a new output directory.

    ``points`` is either a JSON path or an in-memory list of [row, col] pairs.
    """
    if os.path.lexists(output):
        raise FileExistsError("output already exists: " + str(output))
    audit = _load_json(sampling_audit)
    provenance_data = _load_json(provenance)
    selections = _load_json(points) if isinstance(points, (str, Path)) else points
    if selections is None:
        selections = []
    if not isinstance(selections, (list, tuple)):
        raise ValueError("points JSON must be a list of [row, col] pairs")
    product, grid = build_sampled_cloud_product(Path(source), audit, provenance_data)
    return export_product(product, grid, output, cog=cog, points=selections)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="native 19-band MCI pilot GeoTIFF")
    parser.add_argument("--sampling-audit", type=Path, required=True, help="passed sampling audit JSON")
    parser.add_argument("--provenance", type=Path, required=True, help="source run/artifact provenance JSON")
    parser.add_argument("--output", type=Path, required=True, help="new output directory")
    parser.add_argument("--cog", action="store_true", help="also write one COG per indicator")
    parser.add_argument("--points", type=Path, help="JSON array of [row, col] selections")
    args = parser.parse_args(argv)
    receipt = run(args.source, args.sampling_audit, args.provenance, args.output,
                  cog=args.cog, points=args.points)
    print(json.dumps(receipt, ensure_ascii=False, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
