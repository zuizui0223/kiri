"""Run the prespecified MCI regional calibration pilot on a station panel.

Example:
    python -m scripts.mci_calibrate --input station_features.csv --out results/calibration

The output probabilities are held-out-region predictions. A separate final
model bundle is written only after at least two regions have been evaluated.
Outputs remain provisional and do not certify a global climate normal.
"""
from __future__ import annotations

import argparse
from dataclasses import replace
import json
from pathlib import Path

import numpy as np
import pandas as pd

from kiri.mci_calibration import CalibrationConfig, calibrate_panel, write_calibration


def filter_station_dsm(panel: pd.DataFrame, max_difference: float | None):
    """Apply a prespecified geometry-only sensitivity before label eligibility.

    Removed station counts mean IDs with no remaining input rows. A separate
    count identifies IDs with any rows removed, including partial removals.
    """
    keep = pd.Series(True, index=panel.index)
    if max_difference is not None:
        if not np.isfinite(max_difference) or max_difference < 0:
            raise ValueError("max station DSM difference must be finite and nonnegative")
        if "station_minus_dsm_m" not in panel:
            raise ValueError("station_minus_dsm_m is required for the requested sensitivity")
        delta = pd.to_numeric(panel.station_minus_dsm_m, errors="coerce")
        keep = np.isfinite(delta) & delta.abs().le(max_difference)
    retained = panel.loc[keep].copy()
    original_ids = set(panel.station_id.dropna().astype(str))
    retained_ids = set(retained.station_id.dropna().astype(str))
    affected_ids = set(panel.loc[~keep, "station_id"].dropna().astype(str))
    audit = {
        "enabled": max_difference is not None,
        "max_station_dsm_difference_m": max_difference,
        "criterion": "finite station_minus_dsm_m and abs(station_minus_dsm_m) <= threshold",
        "selection_uses_outcomes": False,
        "n_original_rows": len(panel), "n_retained_rows": len(retained),
        "n_removed_rows": int((~keep).sum()),
        "n_original_stations": len(original_ids), "n_retained_stations": len(retained_ids),
        "n_removed_stations": len(original_ids - retained_ids),
        "removed_station_ids": sorted(original_ids - retained_ids),
        "n_stations_with_removed_rows": len(affected_ids),
        "station_count_definition": "removed stations have no retained input rows; counts precede label eligibility",
    }
    return retained, audit


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path, help="Observation/ERA5 feature CSV")
    parser.add_argument("--out", required=True, type=Path, help="Directory for audit tables and models")
    parser.add_argument("--no-final-fit", action="store_true", help="Only evaluate; do not refit models")
    parser.add_argument("--max-station-dsm-difference", type=float, default=None,
                        help="Sensitivity: retain finite absolute station-minus-DSM differences <= this many metres")
    args = parser.parse_args(argv)
    panel = pd.read_csv(args.input, dtype={"station_id": "string", "region": "string"})
    panel, sensitivity = filter_station_dsm(panel, args.max_station_dsm_difference)
    config = replace(CalibrationConfig(), fit_final=not args.no_final_fit)
    result = calibrate_panel(panel, config=config)
    result.metadata["sensitivity_filter"] = sensitivity
    write_calibration(result, args.out)
    print(json.dumps({key: result.metadata[key] for key in (
        "status", "n_input", "n_unknown_labels", "n_core_eligible", "n_stations",
        "n_regions", "n_learned_evaluated_folds", "release_ready")}, indent=2))
    print(f"Wrote held-out evaluation to {args.out}; final model count={len(result.final_models)}")


if __name__ == "__main__":
    main()
