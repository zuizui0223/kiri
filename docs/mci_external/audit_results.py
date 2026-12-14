"""Independently audit saved external MCI results; never fit or select a model.

Usage: python docs/mci_external/audit_results.py --root RESULTS \
    --training-panel ARCHIVED_PANEL.csv.gz --out AUDIT
The result root must contain evaluation/, panel/ and source_inputs/ from CI.
"""
from __future__ import annotations
import argparse
import hashlib
from itertools import combinations
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

MODELS = ('raw_cf', 'train_prevalence', 'logistic_height', 'logistic_thermo', 'hgb_thermo')
CASES = {'reference_frozen_training': 690, 'exclude_alps_1995': 611}
ARCHIVE_SHA = 'b398e6789cc09a76288a8bebdb8115098999b0c1b9a6e1fc85f7f17fbe5aa263'
PROTOCOL_SHA = '563ef8e3d9c95d0c6682b93a07fe5e39d4a56febb4e4819771a97042a656ff0a'


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    frame = pd.read_csv(path, dtype={'station_id': 'string'}, float_precision='round_trip')
    for col in ('slot', 'time', 'time_utc', 'interval_start_utc', 'interval_end_utc'):
        if col in frame:
            frame[col] = pd.to_datetime(frame[col], utc=True, format='mixed')
    return frame


def flag(values):
    mapped = values.astype('string').str.lower().map({'true': True, 'false': False, '1': True, '0': False,
                                                     '1.0': True, '0.0': False})
    if mapped.isna().any():
        raise ValueError('unrecognized or missing boolean audit field')
    return mapped.astype(bool)


def support(d):
    """Independent finite-domain reconstruction of the frozen feature support."""
    numeric = ['height_above_model_m', 'temperature_k', 'relative_humidity_water',
               'saturation_deficit_water_pa', 'cloud_liquid_kg_kg', 'cloud_ice_kg_kg', 'omega_pa_s', 'elevation_m']
    return (d.station_id.notna() & d.region.notna() & d.time.notna() & d.slot.notna()
        & d.latitude.between(-90, 90) & d.longitude.between(-180, 180) & d.raw_cf.between(0, 1)
        & np.isfinite(d[numeric]).all(axis=1) & d.temperature_k.between(100, 400)
        & d.relative_humidity_water.ge(0) & d.cloud_liquid_kg_kg.ge(0) & d.cloud_ice_kg_kg.ge(0)
        & flag(d.thermodynamic_supported) & d.thermodynamic_below_ground_weight.eq(0)
        & d.is_day.astype('string').str.lower().isin(['true', 'false', '0', '1', '0.0', '1.0']))


def key_hash(d):
    keys = sorted(str(r.station_id) + '|' + r.slot.isoformat() for r in d.itertuples())
    return hashlib.sha256('\n'.join(keys).encode()).hexdigest()


def audit(root, training_path, checks, rebuilt, paired, counts):
    def check(name, ok, detail=None):
        checks.append(dict(check=name, passed=bool(ok), detail=detail))
    def near(name, a, b):
        check(name, np.allclose(np.asarray(a, float), np.asarray(b, float), rtol=1e-10, atol=1e-10, equal_nan=True))
    ev, inputs = root / 'evaluation', root / 'source_inputs'
    protocol = json.loads((ev / 'protocol.json').read_text())
    summary = json.loads((ev / 'summary.json').read_text())
    check('frozen_training_input_sha256', digest(training_path) == ARCHIVE_SHA == protocol['training_panel_sha256'] == summary['training_panel_sha256'])
    check('frozen_external_protocol_sha256', digest(ev / 'protocol.json') == PROTOCOL_SHA == summary['protocol_sha256'])
    check('external_panel_input_sha256', digest(root / 'panel/panel.csv.gz') == summary['external_panel_sha256'])
    check('original_transfer_protocol_sha256', digest(ev / 'transfer_protocol.json') == protocol['reference_protocol_sha256'] == summary['transfer_protocol_sha256'])
    for name, sha in summary['output_sha256'].items():
        check('saved_output_sha256:' + name, digest(ev / name) == sha)
    source = read(inputs / 'zeppelin/zeppelin_scan_observations.csv.gz')
    observed = read(inputs / 'sample/observations.csv')
    coverage = read(inputs / 'sample/sampling_coverage.csv')
    sampled = json.loads((inputs / 'sample/summary.json').read_text())
    source_meta = json.loads((inputs / 'zeppelin/zeppelin_netcdf_metadata.json').read_text())
    retrieval = json.loads((inputs / 'zeppelin/zeppelin_reproduction_retrieval.json').read_text())
    check('normalized_source_input_sha256', digest(inputs / 'zeppelin/zeppelin_scan_observations.csv.gz') == sampled['normalized_input_sha256'])
    check('pinned_source_receipts', source_meta['source_sha256'] == protocol['source']['netcdf_sha256'] and retrieval['sha256'] == protocol['source']['archive_sha256'])
    check('fixed_source_and_sample_counts', len(source) == 83755 and len(observed) == 387 and len(coverage) == 1536)
    check('no_reused_source_scan', not observed.source_row_id.duplicated().any() and not source.source_row_id.duplicated().any())
    for col in ['station_id', 'region', 'latitude', 'longitude', 'elevation_m']:
        check('prespecified_site:' + col, observed[col].eq(protocol['site'][col]).all())
    # Rebuild the original calendar and nearest-time matching without the sampler.
    calendar = pd.DatetimeIndex([pd.Timestamp(year=y, month=m, day=1 + (3 * (12 * y + m)) % 7 + 7 * k, hour=h, tz='UTC')
        for y in [2015, 2016, 2017, 2018] for m in range(1, 13) for k in range(4) for h in range(0, 24, 3)]).as_unit('ns')
    check('original_periodic_calendar', coverage.slot.tolist() == calendar.tolist())
    ordered = source.sort_values(['time_utc', 'source_row_id'])
    times = pd.DatetimeIndex(ordered.time_utc).as_unit('ns').asi8
    positions = np.searchsorted(times, calendar.as_unit('ns').asi8)
    left, right = np.maximum(positions - 1, 0), np.minimum(positions, len(times) - 1)
    distance_left, distance_right = abs(times[left] - calendar.asi8), abs(times[right] - calendar.asi8)
    nearest = np.where(distance_left <= distance_right, left, right)
    matched = ((calendar >= source.interval_start_utc.min()) & (calendar <= source.interval_end_utc.max())
               & (np.minimum(distance_left, distance_right) <= 600 * 10**9))
    selected = ordered.iloc[nearest[matched]].reset_index(drop=True)
    check('source_ids_from_time_only_rematching', observed.slot.tolist() == calendar[matched].tolist()
          and observed.source_row_id.tolist() == selected.source_row_id.tolist())
    check('actual_midpoints_preserved', observed.time.tolist() == selected.time_utc.tolist())
    near('coverage_source_ids', coverage.source_row_id, np.where(matched, ordered.source_row_id.to_numpy()[nearest], np.nan))
    for col in ['visibility_mean_m', 'visibility_max_m', 'interval_duration_s', 'temperature_c']:
        near('source_field:' + col, observed[col], selected[col])
    valid = (selected.interval_duration_s.between(300, 420) & selected.visibility_mean_m.ge(0)
             & np.isfinite(selected.visibility_mean_m) & selected.source_cloud_flag.isin(['yes', 'no']))
    yes = selected.source_cloud_flag.eq('yes')
    valid &= yes.eq(selected.visibility_mean_m.lt(1000))
    expected_y = np.where(valid, yes.astype(float), np.nan)
    strict = np.where(valid & (~yes | (selected.visibility_max_m.ge(0) & selected.visibility_max_m.lt(1000))), expected_y, np.nan)
    near('primary_source_labels', observed.y, expected_y)
    near('strict_source_labels', observed.y_strict, strict)
    strict_equal = bool(np.array_equal(expected_y, strict, equal_nan=True))
    train, pred = read(training_path), read(ev / 'predictions.csv.gz')
    membership, fits = read(ev / 'training_membership.csv'), read(ev / 'fits.csv')
    metrics, pairs = read(ev / 'metrics.csv'), read(ev / 'paired_metrics.csv')
    eligible = support(train) & train.y.isin([0, 1]) & train.slot.dt.year.isin([1995, 2015])
    check('external_station_disjoint', set(pred.station_id).isdisjoint(set(train.station_id)))
    check('declared_cases', set(pred.case) == set(CASES) == set(membership.case) == set(fits.case))
    counts.append(dict(stage='normalized_source', year='all', rows=len(source), unique_source_rows=source.source_row_id.nunique()))
    for year in [2015, 2016, 2017, 2018]:
        p = observed.loc[observed.slot.dt.year.eq(year)]
        counts.append(dict(stage='sampled_observations', year=year, rows=len(p), unique_source_rows=p.source_row_id.nunique()))
    clip = json.loads((ev / 'transfer_protocol.json').read_text())['probability_clip']
    for case, ntrain in CASES.items():
        use = eligible & (~(train.region.eq('Alps') & train.slot.dt.year.eq(1995)) if case == 'exclude_alps_1995' else True)
        m = membership.loc[membership.case.eq(case)].sort_values('row_id')
        fit = fits.loc[fits.case.eq(case)].iloc[0]
        check(case + ':complete_training_membership', m.row_id.tolist() == list(range(len(train))))
        check(case + ':training_selection', np.array_equal(flag(m.selected_for_training), use) and int(use.sum()) == ntrain == fit.n_train)
        check(case + ':training_key_hash', key_hash(train.loc[use]) == fit.training_keys_sha256)
        check(case + ':training_labels_and_keys', m.station_id.tolist() == train.station_id.tolist() and m.slot.tolist() == train.slot.tolist())
        near(case + ':archived_training_labels', m.y, train.y)
        p = pred.loc[pred.case.eq(case)].sort_values('slot').reset_index(drop=True)
        o = observed.sort_values('slot').reset_index(drop=True)
        check(case + ':387_sample_rows_preserved', len(p) == 387 and p.slot.tolist() == o.slot.tolist()
              and p.station_id.tolist() == o.station_id.tolist() and p.source_row_id.tolist() == o.source_row_id.tolist() and p.time.tolist() == o.time.tolist())
        for col in ['latitude', 'longitude', 'elevation_m']:
            near(case + ':preserved_site:' + col, p[col], o[col])
        near(case + ':preserved_y', p.y, o.y)
        near(case + ':preserved_y_strict', p.y_strict, o.y_strict)
        check(case + ':calendar_annotations', p.year.eq(p.slot.dt.year).all() and p.month.eq(p.slot.dt.month).all()
              and p.diel.eq(np.where(flag(p.is_day), 'day', 'night')).all())
        physical = support(p)
        finite = np.isfinite(p[['p_' + name for name in MODELS]]).all(axis=1)
        values = p[['p_' + name for name in MODELS]].to_numpy()
        check(case + ':probability_bounds', ((values[np.isfinite(values)] >= 0) & (values[np.isfinite(values)] <= 1)).all())
        check(case + ':reconstructed_support', np.array_equal(flag(p.common_supported), physical)
              and np.array_equal(flag(p.all_models_supported), physical & finite))
        check(case + ':unsupported_predictions_are_missing', p.loc[~physical, ['p_' + name for name in MODELS]].isna().all().all())
        near(case + ':raw_cf_control', p.loc[physical, 'p_raw_cf'], p.loc[physical, 'raw_cf'])
        near(case + ':training_prevalence_control', p.loc[physical, 'p_train_prevalence'], train.loc[use, 'y'].mean())
        for target in ['y', 'y_strict']:
            mask = physical & finite & p[target].notna()
            check(case + ':' + target + ':score_mask', np.array_equal(flag(p['score_eligible_' + target]), mask))
            q = p.loc[mask & p.slot.dt.year.eq(2017)].reset_index(drop=True)
            y, probabilities = q[target].to_numpy(), q[['p_' + name for name in MODELS]].to_numpy()
            days = q.slot.dt.normalize()
            groups = [np.flatnonzero(days.eq(day)) for day in sorted(days.unique())]
            boot = None
            if len(groups) >= 10:
                draws = np.random.default_rng(20261214).integers(0, len(groups), size=(2000, len(groups)))
                errors = (probabilities - y[:, None]) ** 2
                boot = np.array([errors[np.concatenate([groups[i] for i in draw])].mean(axis=0) for draw in draws])
            for j, model in enumerate(MODELS):
                prob = probabilities[:, j]
                bins = pd.DataFrame(dict(station=q.station_id, month=q.slot.dt.month, diel=q.diel, y=y, p=prob)).groupby(['station', 'month', 'diel']).mean()
                values = dict(brier=float(np.mean((prob - y)**2)),
                    log_loss=float(-np.mean(y*np.log(np.clip(prob, clip, 1-clip)) + (1-y)*np.log(np.clip(1-prob, clip, 1-clip)))),
                    roc_auc=float(roc_auc_score(y, prob)) if len(np.unique(y)) == 2 else np.nan,
                    pr_auc=float(average_precision_score(y, prob)) if len(np.unique(y)) == 2 else np.nan,
                    station_month_diel_mae=float((bins.p-bins.y).abs().mean()))
                saved = metrics.loc[metrics.case.eq(case) & metrics.target.eq(target) & metrics.period.eq('primary_2017') & metrics.stratum.eq('all') & metrics.model.eq(model)]
                check(f'{case}:{target}:{model}:one_metric_row', len(saved) == 1)
                record = saved.iloc[0]
                check(f'{case}:{target}:{model}:score_counts', record.n_scored == len(q) and record.n_positive == y.sum() and record.n_utc_sampled_days == len(groups))
                for key, value in values.items():
                    near(f'{case}:{target}:{model}:{key}', value, record[key])
                rebuilt.append(dict(case=case, target=target, model=model, n_scored=len(q), **values))
            for a, b in combinations(range(len(MODELS)), 2):
                lo, hi = np.quantile(boot[:, b]-boot[:, a], [.025, .975]) if boot is not None else [np.nan, np.nan]
                difference = float(np.mean((probabilities[:, b]-y)**2 - (probabilities[:, a]-y)**2))
                saved = pairs.loc[pairs.case.eq(case) & pairs.target.eq(target) & pairs.period.eq('primary_2017') & pairs.stratum.eq('all') & pairs.model_a.eq(MODELS[a]) & pairs.model_b.eq(MODELS[b])]
                check(f'{case}:{target}:{a}:{b}:one_pair_row', len(saved) == 1)
                r = saved.iloc[0]
                near(f'{case}:{target}:{a}:{b}:paired_brier_bootstrap', [difference, lo, hi], [r.brier_b_minus_a, r.brier_difference_day_bootstrap_lower, r.brier_difference_day_bootstrap_upper])
                check(f'{case}:{target}:{a}:{b}:bootstrap_specification', r.bootstrap_seed == 20261214 and r.bootstrap_replicates == 2000 and r.bootstrap_n_days == len(groups))
                paired.append(dict(case=case, target=target, model_a=MODELS[a], model_b=MODELS[b], brier_b_minus_a=difference, lower=lo, upper=hi, sampled_days=len(groups)))
    return dict(source_rows=len(source), sampled_rows=len(observed), prediction_rows=len(pred), strict_equals_primary_on_actual_sample=strict_equal)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ['root', 'training-panel', 'out']:
        p.add_argument('--' + name, type=Path, required=True)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    checks, metrics, pairs, counts, facts = [], [], [], [], {}
    try:
        facts = audit(args.root, args.training_panel, checks, metrics, pairs, counts)
    except Exception as exc:
        checks.append(dict(check='audit_completed_without_exception', passed=False, detail=repr(exc)))
    for name, rows in [('metric_reconstruction.csv', metrics), ('paired_bootstrap_reconstruction.csv', pairs), ('source_row_counts.csv', counts)]:
        pd.DataFrame(rows).to_csv(args.out / name, index=False)
    passed = bool(checks) and all(c['passed'] for c in checks)
    report = dict(status='passed' if passed else 'failed', checks=checks, n_checks=len(checks),
        model_refitted=False, model_retuned=False, evaluator_metric_helpers_imported=False,
        audit_code_sha256=digest(__file__), training_panel_sha256=digest(args.training_panel) if args.training_panel.exists() else None, **facts)
    (args.out / 'audit_summary.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    print(json.dumps({k: report[k] for k in ['status', 'n_checks']}))
    raise SystemExit(0 if passed else 1)


if __name__ == '__main__':
    main()
