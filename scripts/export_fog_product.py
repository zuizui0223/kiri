"""Stream scheduled fog-probability intervals into a reviewable product bundle."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from kiri.product_export import export_product, validate_grid


def _reject_nonfinite(value):
    raise ValueError("nonfinite JSON number: " + value)


def _relative_file(root, value, label):
    if not isinstance(value, str) or not value.strip() or Path(value).is_absolute():
        raise ValueError(label + " must name a relative file")
    path = root / value
    if not path.is_file():
        raise FileNotFoundError(label + " is not a file: " + str(path))
    return path


def run(manifest_path, out, *, cog=False, points=()):
    """Read each NPZ only while updating the shared product accumulator.

    Missing intervals are represented by the accumulator's unresolved gaps.
    An explicit empty ``slots`` list produces a fully unresolved period.
    """
    from kiri.products import ProductAccumulator

    manifest_path = Path(manifest_path)
    specification = json.loads(manifest_path.read_text(encoding="utf-8"),
                               parse_constant=_reject_nonfinite)
    if not isinstance(specification, dict):
        raise ValueError("input manifest must be an object")
    grid = validate_grid(specification.get("grid"))
    metadata = specification.get("metadata")
    if not isinstance(metadata, dict):
        raise ValueError("input manifest must contain metadata")
    slots = specification.get("slots")
    if not isinstance(slots, list):
        raise ValueError("input manifest must contain an explicit slots list")
    domain_mask = None
    if "domain_mask_file" in specification:
        path = _relative_file(manifest_path.parent, specification["domain_mask_file"],
                              "domain_mask_file")
        with np.load(path, allow_pickle=False) as payload:
            if "domain_mask" not in payload:
                raise ValueError("domain-mask NPZ requires the domain_mask key")
            domain_mask = payload["domain_mask"]
        if domain_mask.shape != tuple(grid["shape"]) or domain_mask.dtype != bool:
            raise ValueError("domain mask must be boolean with the exact grid shape")
    accumulator = ProductAccumulator(tuple(grid["shape"]), metadata,
                                     domain_mask=domain_mask)
    for index, slot in enumerate(slots):
        if not isinstance(slot, dict) or not {"start", "end", "file"} <= set(slot):
            raise ValueError(f"slot {index} needs start, end and file")
        path = _relative_file(manifest_path.parent, slot["file"], f"slot {index} file")
        with np.load(path, allow_pickle=False) as payload:
            if not {"probability", "source"} <= set(payload.files):
                raise ValueError(f"slot {index} NPZ requires probability and source")
            mass_keys = set(payload.files) & {"posterior_resolved_mass", "resolved_mass"}
            if len(mass_keys) > 1:
                raise ValueError(f"slot {index} has ambiguous posterior support keys")
            # ``resolved_mass`` is the explicit alias returned by query_liquid.
            support = ({"posterior_resolved_mass": payload[next(iter(mass_keys))]}
                       if mass_keys else {})
            accumulator.update(payload["probability"], payload["source"],
                               slot["start"], slot["end"], **support)
    return export_product(accumulator.finish(), grid, out, points=points, cog=cog)


def _point(value):
    try:
        parts = value.split(",")
        if len(parts) != 2:
            raise ValueError
        return tuple(int(part) for part in parts)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("point must be ROW,COL with integer indices") from exc


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, help="input JSON manifest")
    parser.add_argument("--out", required=True, help="new output directory; never overwritten")
    parser.add_argument("--cog", action="store_true", help="also export one COG per indicator")
    parser.add_argument("--point", action="append", default=[], type=_point,
                        help="zero-based ROW,COL; repeat for multiple selections")
    args = parser.parse_args(argv)
    try:
        result = run(args.manifest, args.out, cog=args.cog, points=args.point)
    except (ValueError, FileExistsError, FileNotFoundError, RuntimeError, ImportError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()
