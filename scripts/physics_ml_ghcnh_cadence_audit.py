"""Post-acquisition descriptive fixed-cadence feasibility audit; not V037 validation."""
import argparse
import concurrent.futures
import hashlib
import io
import json
from pathlib import Path

import numpy as np
import pandas as pd

CADENCES = (1, 3, 6)
YEAR_HOURS = pd.date_range('2025-01-01', '2026-01-01', freq='h', inclusive='left', tz='UTC')


def paired_support(original, current):
    """Describe the same sites on the hourly lattice and one coarser grid."""
    old_n, old_known = int(original.n.sum()), int(original.known.sum())
    new_n, new_known = int(current.n.sum()), int(current.known.sum())
    off_n, off_known = old_n - new_n, old_known - new_known
    off_unsupported = int(original.no_supported_routine_report.sum()
                          - current.no_supported_routine_report.sum())
    off_present = int(original.candidate_report_present.sum()
                      - current.candidate_report_present.sum())
    return dict(
        sites=len(original), zones=int(current.zone.nunique()),
        hourly_nominal_hours=old_n, grid_nominal_hours=new_n,
        hourly_known_hours=old_known, grid_known_hours=new_known,
        hourly_pooled_known_fraction=old_known / old_n if old_n else None,
        grid_pooled_known_fraction=new_known / new_n if new_n else None,
        off_grid_known_fraction=off_known / off_n if off_n else None,
        known_hours_retained_fraction=new_known / old_known if old_known else None,
        nominal_hours_retained_fraction=new_n / old_n if old_n else None,
        off_grid_no_supported_report_fraction=off_unsupported / off_n if off_n else None,
        off_grid_candidate_report_fraction=off_present / off_n if off_n else None,
        hourly_median_coverage=float(original.coverage.median()) if len(original) else None,
        grid_median_coverage=float(current.coverage.median()) if len(current) else None,
        hourly_positive_sites=int(original.fog.gt(0).sum()),
        grid_positive_sites=int(current.fog.gt(0).sum()))


def high_band_grid_concentration(q):
    """Post-hoc transition groups diagnose support; they never select a new plan."""
    old = q[q.cadence_hours.eq(1) & q.band.eq(2)].set_index('STATION')
    result = {}
    for cadence in (3, 6):
        now = q[q.cadence_hours.eq(cadence) & q.band.eq(2)].set_index('STATION').loc[old.index]
        masks = {
            'all_high': np.ones(len(old), dtype=bool),
            'gained_support_vs_hourly': ~old.coverage_qualified & now.coverage_qualified,
            'lost_support_vs_hourly': old.coverage_qualified & ~now.coverage_qualified,
        }
        result[str(cadence)] = {
            name: paired_support(old[mask], now[mask]) for name, mask in masks.items()
        }
    return result


def one(path, reference, shards_root):
    raw = path.read_bytes()
    d = pd.read_csv(io.BytesIO(raw), compression='gzip', dtype={'STATION': str, 'GHCN_ID': str},
                    usecols=['slot', 'STATION', 'GHCN_ID', 'fog', 'reference', 'night', 'time', 'unknown_reason'])
    sid = str(reference['STATION'])
    if not d.STATION.eq(sid).all() or not d.GHCN_ID.eq(reference['GHCN_ID']).all():
        raise ValueError('decoded station identity')
    d['slot'] = pd.to_datetime(d.slot, utc=True, errors='raise')
    if not pd.DatetimeIndex(d.slot).equals(YEAR_HOURS):
        raise ValueError('complete ordered nominal-year lattice')
    if not d.reference.isin([True, False]).all() or (d.reference & ~d.night).any():
        raise ValueError('reference mask')
    if not d.fog.dropna().isin([0., 1.]).all():
        raise ValueError('binary frozen labels')
    sampled_dates = pd.DatetimeIndex([pd.Timestamp(year=2025, month=m, day=day, tz='UTC')
        for m in range(1, 13) for day in (1, 8, 15, 22)])
    expected_reference = d.night & ~d.slot.dt.normalize().isin(sampled_dates)
    if not d.reference.eq(expected_reference).all():
        raise ValueError('frozen reference date mask')
    keys = {k: reference[k] for k in ['STATION', 'GHCN_ID', 'LONGITUDE', 'LATITUDE', 'ELEVATION', 'band', 'zone', 'block']}
    rows, monthly, reasons, hours = [], [], [], []
    for cadence in CADENCES:
        selected = d.reference & d.slot.dt.hour.mod(cadence).eq(0)
        q = d[selected]
        n, known, fog = len(q), int(q.fog.notna().sum()), int(q.fog.eq(1).sum())
        coverage = known / n if n else 0.
        month_passes = 0
        for month in range(1, 13):
            a = q[q.slot.dt.month.eq(month)]
            mn, mk = len(a), int(a.fog.notna().sum())
            passed = bool(mn and mk / mn >= .5)
            month_passes += passed
            monthly.append(dict(STATION=sid, band=int(reference['band']), zone=reference['zone'],
                                cadence_hours=cadence, month=month, n=mn, known=mk,
                                coverage=mk / mn if mn else None, half_known=passed))
        qualified = bool(n and coverage >= .7 and month_passes >= 10)
        r = dict(**keys, cadence_hours=cadence, n=n, known=known, fog=fog,
                 coverage=coverage, months_at_half_known=month_passes, coverage_qualified=qualified,
                 report_rate=fog / known if known else None,
                 no_supported_routine_report=int(q.unknown_reason.eq('no_supported_routine_report').sum()),
                 candidate_report_present=int(q.time.notna().sum()),
                 present_but_unknown=int((q.time.notna() & q.fog.isna()).sum()))
        if cadence == 1:
            expected = (int(reference['ref_n']), int(reference['ref_known']), int(reference['ref_fog']),
                        int(reference['ref_months']), bool(reference['ref_ok']))
            if (n, known, fog, month_passes, qualified) != expected:
                raise ValueError('original 1h reference replay ' + sid)
            if not np.isclose(coverage, reference['ref_coverage'], rtol=0, atol=1e-12):
                raise ValueError('original hourly coverage replay')
        rows.append(r)
        for reason, count in q.unknown_reason.value_counts(dropna=False).items():
            reasons.append(dict(STATION=sid, band=int(reference['band']), zone=reference['zone'],
                                cadence_hours=cadence, reason=str(reason), n=int(count)))
    for hour in range(24):
        q = d[d.reference & d.slot.dt.hour.eq(hour)]
        hours.append(dict(STATION=sid, band=int(reference['band']), zone=reference['zone'], utc_hour=hour,
                          n=len(q), known=int(q.fog.notna().sum()),
                          candidate_report_present=int(q.time.notna().sum()),
                          no_supported_routine_report=int(q.unknown_reason.eq('no_supported_routine_report').sum())))
    provenance = dict(STATION=sid, file=str(path.relative_to(shards_root)), bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest())
    return rows, monthly, reasons, hours, provenance


def run(refs, shards, out):
    refs, shards, out = map(Path, (refs, shards, out))
    out.mkdir(parents=True, exist_ok=True)
    ref_path = refs / 'reference_sites.csv.gz' if refs.is_dir() else refs
    ref = pd.read_csv(ref_path, dtype={'STATION': str, 'GHCN_ID': str, 'zone': str, 'block': str})
    if len(ref) != 501 or ref.STATION.duplicated().any() or not ref.status.eq('ok').all():
        raise ValueError('fixed complete 501-site acquisition frame')
    files = sorted(shards.glob('**/decoded/*_2025.csv.gz'))
    ids = [f.name.split('_')[0] for f in files]
    if len(files) != 501 or len(set(ids)) != 501 or set(ids) != set(ref.STATION):
        raise ValueError('decoded-file denominator')
    lookup = {r['STATION']: r for r in ref.to_dict('records')}
    rows, monthly, reasons, hours, provenance = [], [], [], [], []
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        jobs = {pool.submit(one, f, lookup[sid], shards): sid for f, sid in zip(files, ids)}
        for done, future in enumerate(concurrent.futures.as_completed(jobs), 1):
            r, m, a, h, p = future.result()
            rows.extend(r); monthly.extend(m); reasons.extend(a); hours.extend(h); provenance.append(p)
            if done % 100 == 0:
                print(json.dumps(dict(processed=done)), flush=True)
    q = pd.DataFrame(rows).sort_values(['cadence_hours', 'STATION'])
    q.to_csv(out / 'station_cadence_coverage.csv', index=False)
    pd.DataFrame(monthly).sort_values(['cadence_hours', 'STATION', 'month']).to_csv(out / 'monthly_cadence_coverage.csv', index=False)
    a = pd.DataFrame(reasons)
    a.sort_values(['cadence_hours', 'STATION', 'reason']).to_csv(out / 'reason_counts.csv', index=False)
    pd.DataFrame(hours).sort_values(['STATION', 'utc_hour']).to_csv(out / 'hour_of_day_coverage.csv', index=False)
    original = q[q.cadence_hours.eq(1)].set_index('STATION')
    report = dict(status='post_acquisition_descriptive_fixed_cadence_support', original_hourly_gate=False,
        descriptive_only=True, prespecified_primary_hourly_result_unchanged=True,
        grids={'1': 'all reference UTC hours', '3': 'reference hours where UTC hour%3==0',
               '6': 'reference hours where UTC hour%6==0'},
        thresholds_used_for_descriptive_comparability={'annual_known_fraction': .7, 'months_at_half_known': 10},
        reference_mask='existing reference=True: night and outside all48sampledUTCdates',
        groups={}, input_reference_sha256=hashlib.sha256(ref_path.read_bytes()).hexdigest(),
        warning='This audit was specified after V037 labels were opened. Coarser grids change the report-based temporal estimand and cannot make the original hourly gate pass. No model predictions, fitting, station reselection or threshold relaxation. No_supported_routine_report can include absent, unsupported-source or unverified-identity records; it does not prove that no raw observation was made.')
    for cadence, s in q.groupby('cadence_hours'):
        report['groups'][str(cadence)] = {}
        for name, g in [('all', s), ('high1500', s[s.band.eq(2)]), ('mid500', s[s.band.eq(1)]), ('low500', s[s.band.eq(0)])]:
            qualified = g[g.coverage_qualified]
            old = original.loc[g.STATION]
            now = g.set_index('STATION').loc[old.index]
            gained = now[~old.coverage_qualified & now.coverage_qualified]
            lost = now[old.coverage_qualified & ~now.coverage_qualified]
            reason_counts = a[a.cadence_hours.eq(cadence) & a.STATION.isin(g.STATION)].groupby('reason').n.sum().to_dict()
            r = dict(planned_sites=len(g), coverage_qualified_sites=len(qualified),
                     zones=int(qualified.zone.nunique()), positive_sites=int(qualified.fog.gt(0).sum()),
                     annual_70pct_sites=int(g.coverage.ge(.7).sum()), months_10plus_sites=int(g.months_at_half_known.ge(10).sum()),
                     gained_vs_hourly=len(gained), lost_vs_hourly=len(lost),
                     median_coverage=float(g.coverage.median()),
                     nominal_reference_hours=int(g.n.sum()), known_reference_hours=int(g.known.sum()),
                     pooled_known_fraction=float(g.known.sum() / g.n.sum()),
                     candidate_report_present=int(g.candidate_report_present.sum()),
                     reason_counts={str(k): int(v) for k, v in reason_counts.items()})
            report['groups'][str(cadence)][name] = r
            print(json.dumps(dict(cadence=cadence, group=name,
                                 **{k: v for k, v in r.items() if k != 'reason_counts'})), flush=True)
    if report['groups']['1']['high1500']['coverage_qualified_sites'] != 29:
        raise ValueError('hourly primary result changed')
    report['high_band_grid_concentration'] = high_band_grid_concentration(q)
    compact = [dict(cadence_hours=int(cadence), band=band,
                    **{k: v for k, v in values.items() if k != 'reason_counts'})
               for cadence, groups in report['groups'].items() for band, values in groups.items()]
    pd.DataFrame(compact).to_csv(out / 'cadence_summary.csv', index=False)
    (out / 'summary.json').write_text(json.dumps(report, indent=2, allow_nan=False))
    (out / 'input_manifest.json').write_text(json.dumps(sorted(provenance, key=lambda r: r['STATION']), indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('refs', 'shards', 'out'):
        parser.add_argument('--' + key, required=True)
    run(**vars(parser.parse_args()))
