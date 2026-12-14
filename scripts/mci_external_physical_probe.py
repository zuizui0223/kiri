"""Check ERA5 support at the fixed Zeppelin position without reading outcomes."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd

from kiri import mci
from kiri.mci_features import collocate_profiles
from kiri.mci_thermodynamics import hybrid_pressure, THERMODYNAMIC_FIELDS
from scripts.mci_era5 import Source, valid_columns
from scripts.mci_external_sample import load_protocol


def run(protocol_path, out):
    protocol_path, out = Path(protocol_path), Path(out)
    protocol = load_protocol(protocol_path)
    site = protocol['site']
    points = pd.DataFrame([
        dict(position=name, longitude=site['longitude'], latitude=site['latitude'], elevation_m=height)
        for name, height in [('published_gcvi_inlet', site['elevation_m']),
                             ('inferred_fm120', site['fm120_inferred_height_m']),
                             ('facility_ground', site['facility_ground_m'])]
    ])
    stamp = pd.Timestamp(year=protocol['primary_year'], month=1, day=1, tz='UTC')
    report = dict(status='incomplete', release_ready=False,
        purpose='Outcome-free physical support probe, not an accuracy or coordinate-survey validation',
        protocol_sha256=hashlib.sha256(protocol_path.read_bytes()).hexdigest(),
        slot=stamp.isoformat(), observations_read=False, predictions_examined=False)
    out.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    source = None
    try:
        source = Source(thermodynamics=True)
        ids = np.unique(mci.bilinear_corners(points.longitude, points.latitude)[0])
        reference_pa = hybrid_pressure([101325.], source.hybrid_a, source.hybrid_b, [136, 137])[:, 0]
        expected_pa = np.array([100953.63, 101204.94])
        reference_ok = bool(np.allclose(reference_pa, expected_pa, atol=.02, rtol=0))
        report['hybrid_reference_check'] = dict(computed_pa=reference_pa.tolist(),
            published_rounded_pa=expected_pa.tolist(), tolerance_pa=.02, ok=reference_ok)
        if not reference_ok:
            raise ValueError('hybrid coefficients differ from the published L137 reference')
        fields = source.fetch_features(stamp, ids)
        values = collocate_profiles(points.longitude, points.latitude, points.elevation_m, ids, **fields)
        sampled = pd.concat([points, pd.DataFrame(values)], axis=1)
        thermal = fields['thermodynamics']
        pressure = thermal['pressure_pa']
        pressure_ok = bool((np.isfinite(pressure) & (pressure > 0) & (pressure <= 120000)).all()
                           and (np.diff(pressure, axis=0) > 0).all())
        finite_thermal = bool(all(np.isfinite(thermal[name]).all() for name in THERMODYNAMIC_FIELDS))
        core_ok = bool(valid_columns(fields['h'], fields['c'], fields['precip_mm_h']).all())
        supported = (sampled.thermodynamic_supported.astype(bool)
                     & sampled.thermodynamic_below_ground_weight.eq(0))
        report.update(source=source.thermodynamic_metadata, source_columns=len(ids),
            core_values_valid=core_ok, pressure_valid=pressure_ok, thermal_values_finite=finite_thermal,
            supported_points=int(supported.sum()), all_three_positions_supported=bool(supported.all()),
            points=json.loads(sampled.to_json(orient='records', double_precision=12)),
            source_qc=source.last_thermodynamic_qc.copy(), precipitation_qc=source.last_precip_qc.copy())
        if not (core_ok and pressure_ok and finite_thermal and bool(supported.all())):
            raise ValueError('fixed site fails the physical support gate')
        report['status'] = 'complete'
    except Exception as exc:
        report['error'] = repr(exc)
        raise
    finally:
        if source is not None:
            source.close()
        report['elapsed_seconds'] = time.perf_counter() - started
        (out / 'probe.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    print(json.dumps({k: report[k] for k in ['status', 'supported_points', 'elapsed_seconds', 'release_ready']}))
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--protocol', required=True)
    parser.add_argument('--out', required=True)
    args = parser.parse_args()
    run(args.protocol, args.out)
