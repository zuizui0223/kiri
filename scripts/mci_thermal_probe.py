"""Small, outcome-free reads that gate the MCI thermodynamic pilot.

These checks assess physical units/support and real source availability;
they do not validate cloud immersion or establish full-period coverage.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd

from kiri import mci
from kiri.mci_features import collocate_profiles
from kiri.mci_thermodynamics import hybrid_pressure, THERMODYNAMIC_FIELDS
from scripts.mci_era5 import Source, coverage_checkpoints, valid_columns


# Fixed reported Phase C coordinates, not claims about surveyed sensor positions.
LOCATIONS = pd.DataFrame([
    dict(station_id="60010099999", name="Izana_reported", latitude=28.316667,
         longitude=-16.5, elevation_m=2368.),
    dict(station_id="06730099999", name="Jungfraujoch_reported", latitude=46.55,
         longitude=7.983333, elevation_m=3576.),
])


def run(out, years=(1995, 2005, 2015, 2018)):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    report = dict(status="incomplete", release_ready=False,
                  scope="outcome-free physical/source support probe at two reported station positions",
                  locations=LOCATIONS.to_dict("records"), years=list(years), checkpoints=[])
    started = time.perf_counter()
    source = Source(thermodynamics=True)
    report["source_open_seconds"] = time.perf_counter() - started
    report["source"] = source.thermodynamic_metadata
    ids = np.unique(mci.bilinear_corners(LOCATIONS.longitude, LOCATIONS.latitude)[0])
    try:
        # Independent rounded values from ECMWF's published L137 table,
        # which assumes surface pressure 1013.25 hPa. Tolerance includes its
        # 0.0001 hPa tabulation rounding, not an empirical fitted tolerance.
        reference_pa = hybrid_pressure([101325.], source.hybrid_a, source.hybrid_b, [136, 137])[:, 0]
        expected_pa = np.array([100953.63, 101204.94])
        reference_ok = bool(np.allclose(reference_pa, expected_pa, atol=.02, rtol=0))
        report["hybrid_reference_check"] = dict(levels=[136, 137], computed_pa=reference_pa.tolist(),
                                               published_rounded_pa=expected_pa.tolist(),
                                               tolerance_pa=.02, ok=reference_ok)
        if not reference_ok:
            raise ValueError("source hybrid coefficients disagree with published L137 reference pressures")
        for stamp in coverage_checkpoints(years):
            rec = dict(slot=stamp.isoformat(), status="failed")
            t0 = time.perf_counter()
            try:
                fields = source.fetch_features(stamp, ids)
                values = collocate_profiles(LOCATIONS.longitude, LOCATIONS.latitude,
                                            LOCATIONS.elevation_m, ids, **fields)
                core_valid = valid_columns(fields["h"], fields["c"], fields["precip_mm_h"])
                thermal = fields["thermodynamics"]
                pressure = thermal["pressure_pa"]
                pressure_valid = (np.isfinite(pressure).all(0)
                                  & (pressure > 0).all(0) & (pressure <= 120000).all(0)
                                  & (np.diff(pressure, axis=0) > 0).all(0))
                finite_profiles = np.logical_and.reduce([np.isfinite(thermal[name]).all(0) for name in THERMODYNAMIC_FIELDS])
                points = pd.concat([LOCATIONS.reset_index(drop=True), pd.DataFrame(values)], axis=1)
                supported = int(points.thermodynamic_supported.sum())
                ok = bool(core_valid.all() and pressure_valid.all() and finite_profiles.all() and supported == len(LOCATIONS))
                rec.update(status="ok" if ok else "invalid_values", source_columns=len(ids),
                           core_valid_columns=int(core_valid.sum()), pressure_valid_columns=int(pressure_valid.sum()),
                           finite_thermal_columns=int(finite_profiles.sum()), thermal_supported_points=supported,
                           points=json.loads(points.to_json(orient="records", double_precision=12)),
                           source_qc=source.last_thermodynamic_qc.copy(),
                           precipitation_qc=source.last_precip_qc.copy())
            except Exception as exc:
                rec["error"] = repr(exc)
            rec["seconds"] = time.perf_counter() - t0
            report["checkpoints"].append(rec)
            (out / "probe.json").write_text(json.dumps(report, indent=2, allow_nan=False))
            print(json.dumps({key: value for key, value in rec.items() if key not in ("points", "source_qc")}), flush=True)
    finally:
        source.close()
    report["status"] = "complete" if (len(report["checkpoints"]) == len(coverage_checkpoints(years))
                                       and all(row["status"] == "ok" for row in report["checkpoints"])) else "incomplete"
    report["elapsed_seconds"] = time.perf_counter() - started
    (out / "probe.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    if report["status"] != "complete":
        raise RuntimeError("thermodynamic probe failed; do not launch the full extraction")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True)
    parser.add_argument("--years", nargs="+", type=int, default=[1995, 2005, 2015, 2018])
    args = parser.parse_args()
    result = run(args.out, args.years)
    print(json.dumps({key: value for key, value in result.items() if key not in ("source", "checkpoints")}), flush=True)
