"""Registered Brocken transfer diagnostic for observation ascertainment.

The original confirmed-fog target is preserved. A second training endpoint is
QC-accepted visibility below 1 km, which need not be fog or canopy immersion.
Only archived 1995/2015 data fit either candidate family. DWD observations are
used for source coverage and subsequent scoring, never fitting or tuning.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from kiri import mci
from kiri.mci_calibration import _json_safe, _numeric, _prepare_panel, _scores
from kiri.mci_transfer import (ALL_FEATURES, MODELS, _boolean, _features,
                               _fit_bundle, _predict, _support, _training_hash)
from scripts.mci_transfer import config_from_protocol, sha256_file


ROOT = Path(__file__).resolve().parents[1]
ENDPOINTS = ('confirmed_fog', 'measured_low_visibility')
CASES = ('reference_frozen_training', 'exclude_alps_1995')
TARGETS = ('y_low_visibility_qn3', 'y_confirmed_fog_qn3')
PREDICTIONS = tuple('p_' + name for name in MODELS)


def load_protocol(path):
    protocol = json.loads(Path(path).read_text())
    if (protocol.get('protocol_id') != 'mci-dwd-ascertainment-transfer-1'
            or protocol.get('development_years') != [1995, 2015]
            or protocol.get('evaluation_years') != [2020]
            or protocol.get('models') != list(MODELS)
            or protocol.get('training_endpoints') != list(ENDPOINTS)
            or protocol.get('training_cases') != list(CASES)
            or protocol.get('evaluation_targets') != list(TARGETS)):
        raise ValueError('unrecognized DWD analysis protocol or candidate set')
    if any(protocol.get(key, False) for key in ('allow_external_label_training',
            'allow_outcome_based_source_or_time_selection', 'final_refit', 'release_ready')):
        raise ValueError('this diagnostic cannot train on external outcomes or release a map')
    if protocol['quality_amendment']['analysis_accepted_qn'] != [3]:
        raise ValueError('the recorded analysis uses the explicitly amended QN3 endpoint')
    if sha256_file(ROOT/protocol['source_protocol']) != protocol['source_protocol_sha256']:
        raise ValueError('the original frozen source protocol changed')
    return protocol


def source_receipt_hashes():
    return dict(protocol_sha256=sha256_file(ROOT/'docs/mci_dwd_visibility/protocol.json'),
        source_manifest_sha256=sha256_file(ROOT/'docs/mci_dwd_visibility/source_manifest.json'),
        qn3_addendum_sha256=sha256_file(ROOT/'docs/mci_dwd_visibility/qn3_diagnostic_addendum.json'),
        source_parser_sha256=sha256_file(ROOT/'scripts/mci_dwd_visibility.py'))


def verify_source_receipt(summary, source_path):
    expected = source_receipt_hashes()
    for name, digest in expected.items():
        if summary.get(name) != digest:
            raise ValueError('normalized source provenance differs from its frozen inputs: '+name)
    if summary['outputs']['hourly_observations.csv.gz']['sha256'] != sha256_file(source_path):
        raise ValueError('normalized source calendar differs from its recorded hash')
    return expected


def training_visibility_labels(data):
    """Define a different endpoint; never modify the archived confirmed-fog y."""
    vis = _numeric(data, 'visibility_m')
    qc = data.visibility_qc.astype('string').str.strip().str.replace(r'\.0$', '', regex=True)
    valid = vis.between(0, 160000) & qc.isin(['1', '5'])
    labels = vis.lt(1000).astype(float).where(valid)
    known = data.y.notna()
    if (known & (labels.isna() | labels.ne(data.y))).any():
        raise ValueError('archived known fog labels conflict with the measured visibility endpoint')
    return labels


def select_training(development, features, endpoint, case, config):
    labels = development.y if endpoint == ENDPOINTS[0] else training_visibility_labels(development)
    eligible = (_support(development, features) & development.year.isin(config.development_years)
                & labels.notna())
    selected = eligible.copy()
    if case == CASES[1]:
        selected &= ~(development.region.eq('Alps') & development.year.eq(1995))
    train = development.loc[selected].copy()
    train['y_original_confirmed_fog'] = train.y
    train['y'] = labels.loc[selected]
    return train, eligible, selected


def validate_binary(data, names):
    for name in names:
        values = _numeric(data, name)
        if name not in data or (data[name].notna() & ~values.isin([0., 1.])).any():
            raise ValueError('target must be present and binary or missing: ' + name)
        data[name] = values


def coverage_row(data, label_column, **keys):
    known = data[label_column].notna()
    positive = int(data[label_column].sum())
    return dict(keys, n_input=len(data), n_known=int(known.sum()),
                n_unknown=int((~known).sum()), n_positive=positive,
                n_negative=int(known.sum()) - positive,
                observed_frequency=float(data[label_column].mean()) if known.any() else np.nan,
                lower_frequency=float(positive / len(data)) if len(data) else np.nan,
                upper_frequency=float((positive + (~known).sum()) / len(data)) if len(data) else np.nan)


def sample(source, protocol):
    data = source.copy()
    data['time'] = pd.to_datetime(data.time, utc=True, errors='raise')
    if data.duplicated(['station_id', 'time']).any():
        raise ValueError('duplicate station/hour in source calendar')
    site = protocol['site']
    if set(data.station_id.dropna()) != {site['station_id']}:
        raise ValueError('unexpected DWD station identity')
    validate_binary(data, TARGETS + ('y_low_visibility_qn10', 'y_confirmed_fog_qn10'))
    data = data.loc[data.time.dt.year.isin(protocol['evaluation_years'])].copy()
    calendar = pd.date_range('2020-01-01', '2021-01-01', freq='h', inclusive='left', tz='UTC')
    if len(data) != len(calendar) or set(data.time) != set(calendar):
        raise ValueError('source must retain the complete 8784-hour primary calendar')
    data = data.sort_values('time').reset_index(drop=True)
    height = _numeric(data, 'measurement_elevation_m')
    declared = _boolean(data.height_query_supported, 'height_query_supported')
    instrumental = data.visibility_method.eq('I')
    if (declared & (~instrumental | ~np.isfinite(height))).any():
        raise ValueError('height support cannot be assigned to human observations or missing heights')
    if not np.isclose(height[declared], site['elevation_m'], atol=1e-8, rtol=0).all():
        raise ValueError('dated instrument height differs from registered site')
    for name in ('latitude', 'longitude'):
        if not np.isclose(_numeric(data, name), site[name], atol=1e-8, rtol=0).all():
            raise ValueError('DWD geographic epoch differs from registered site')
    data['feature_metadata_supported'] = declared & instrumental & np.isfinite(height)
    data['is_day'] = [bool(mci.solar_elevation(t, site['longitude'], site['latitude']) > 0)
                      for t in data.time]
    data['diel'] = np.where(data.is_day, 'day', 'night')
    data['month'] = data.time.dt.month
    slots = mci.slots(protocol['evaluation_years']).tz_localize('UTC')
    calendar_slots = data.set_index('time').loc[slots].reset_index(names='time')
    calendar_slots['slot'] = calendar_slots.time
    observations = calendar_slots.loc[calendar_slots.feature_metadata_supported].copy()
    observations['elevation_m'] = observations.measurement_elevation_m
    observations['y'] = observations[protocol['primary_target']]
    observations['region'] = site['region']
    observations['offset_minutes'] = 0.
    rows = []
    for scope, frame in [('all_calendar', data), ('metadata_supported_calendar', data.loc[data.feature_metadata_supported]),
                         ('all_fixed_slots', calendar_slots), ('feature_input_slots', observations)]:
        for target in TARGETS + ('y_low_visibility_qn10', 'y_confirmed_fog_qn10'):
            rows.append(coverage_row(frame, target, scope=scope, target=target, month='all', diel='all'))
            for (month, diel), group in frame.groupby(['month', 'diel'], sort=True):
                rows.append(coverage_row(group, target, scope=scope, target=target, month=int(month), diel=diel))
    report = dict(status='sampled' if len(observations) else 'no_height_supported_slots',
        n_calendar=len(data), n_fixed_slots=len(slots), n_feature_input=len(observations),
        n_metadata_unsupported_slots=int((~calendar_slots.feature_metadata_supported).sum()),
        selection='Exact fixed calendar and dated measurement height, never target availability or value',
        quality='Explicit QN3 analysis; original QN10 targets retained with their actual support',
        release_ready=False, full_calendar_prediction=False, forest_canopy_truth=False)
    return observations, calendar_slots, pd.DataFrame(rows), report


def bootstrap_difference(part, target, a, b, settings):
    delta = (part[b] - part[target]) ** 2 - (part[a] - part[target]) ** 2
    grouped = pd.DataFrame({'delta': delta, 'day': part.slot.dt.normalize()}).groupby('day')
    sums, counts = grouped.delta.sum().to_numpy(), grouped.size().to_numpy()
    days = len(counts)
    if days < settings['min_days']:
        return np.nan, np.nan, days
    draws = np.random.default_rng(settings['random_state']).integers(0, days,
        size=(settings['replicates'], days))
    values = sums[draws].sum(axis=1) / counts[draws].sum(axis=1)
    lower, upper = np.quantile(values, [.025, .975])
    return float(lower), float(upper), days


def metric(part, target, prediction, clip):
    result = _scores(part[target], part[prediction], clip)
    groups = part.groupby(['station_id', 'month', 'diel']).agg(
        observed=(target, 'mean'), predicted=(prediction, 'mean'))
    result['station_month_diel_mae'] = float((groups.predicted-groups.observed).abs().mean()) if len(groups) else np.nan
    result['n_station_month_diel_bins'] = len(groups)
    return result


def score_tables(predictions, protocol, config):
    metrics, coverage, pairs = [], [], []
    for case in CASES:
        by_endpoint = {key: group for key, group in predictions.loc[predictions.case.eq(case)].groupby('training_endpoint')}
        # All families and training cases share the global complete-prediction
        # mask, so differences cannot gain an advantage from a smaller sample.
        for endpoint, pool in by_endpoint.items():
            for target in TARGETS:
                for stratum in ('all', 'day', 'night'):
                    sub = pool if stratum == 'all' else pool.loc[pool.diel.eq(stratum)]
                    part = sub.loc[sub.global_prediction_support & sub[target].notna()]
                    keys = dict(case=case, training_endpoint=endpoint, target=target, stratum=stratum)
                    cov = coverage_row(sub, target, **keys)
                    cov.update(n_scored=len(part), n_scored_positive=int(part[target].sum()),
                        n_physical_supported=int(sub.common_supported.sum()),
                        n_global_prediction_supported=int(sub.global_prediction_support.sum()))
                    coverage.append(cov)
                    for model in MODELS:
                        metrics.append(dict(keys, model=model, n_scored=len(part),
                            n_positive=int(part[target].sum()), n_sampled_days=int(part.slot.dt.normalize().nunique()),
                            **metric(part, target, 'p_'+model, config.probability_clip)))
                    for model in MODELS[1:]:
                        lo, hi, days = bootstrap_difference(part, target, 'p_raw_cf', 'p_'+model, protocol['bootstrap'])
                        pairs.append(dict(keys, comparison='candidate_minus_raw_cf', model=model,
                            n_scored=len(part), n_sampled_days=days,
                            delta_brier=float(((part['p_'+model]-part[target])**2-(part.p_raw_cf-part[target])**2).mean()),
                            lower_95=lo, upper_95=hi))
        old = by_endpoint[ENDPOINTS[0]].set_index(['station_id', 'slot'])
        new = by_endpoint[ENDPOINTS[1]].set_index(['station_id', 'slot'])
        if not old.index.equals(new.index):
            raise AssertionError('endpoint predictions do not share an exact evaluation population')
        joined = new.copy()
        joined['p_old_thermo'] = old.p_logistic_thermo
        joined = joined.reset_index()
        for target in TARGETS:
            for stratum in ('all', 'day', 'night'):
                sub = joined if stratum == 'all' else joined.loc[joined.diel.eq(stratum)]
                part = sub.loc[sub.global_prediction_support & sub[target].notna()]
                lo, hi, days = bootstrap_difference(part, target, 'p_old_thermo', 'p_logistic_thermo', protocol['bootstrap'])
                pairs.append(dict(case=case, training_endpoint='measured_low_visibility_vs_confirmed_fog',
                    target=target, stratum=stratum, comparison='visibility_thermo_minus_fog_thermo',
                    model='logistic_thermo', n_scored=len(part), n_sampled_days=days,
                    delta_brier=float(((part.p_logistic_thermo-part[target])**2-(part.p_old_thermo-part[target])**2).mean()),
                    lower_95=lo, upper_95=hi))
    return pd.DataFrame(metrics), pd.DataFrame(coverage), pd.DataFrame(pairs)


def reconcile_sampled_panel(external, observations):
    """Feature extraction may add predictors, but may not choose outcome rows."""
    expected = observations.copy()
    for name in ('slot', 'time'):
        expected[name] = pd.to_datetime(expected[name], utc=True, errors='raise')
    keys = ['station_id', 'slot']
    if expected.duplicated(keys).any():
        raise ValueError('duplicate station/slot in sampled observation ledger')
    expected = expected.set_index(keys).sort_index()
    actual = external.set_index(keys).sort_index()
    if not actual.index.equals(expected.index):
        raise ValueError('feature panel keys differ from the exact sampled observation ledger')
    for name in ('time', 'visibility_method'):
        if not actual[name].equals(expected[name]):
            raise ValueError('feature extraction altered source observations: '+name)
    for name in ('is_day', 'height_query_supported'):
        if not _boolean(actual[name], name).equals(_boolean(expected[name], name)):
            raise ValueError('feature extraction altered source observations: '+name)
    for name in ('latitude', 'longitude', 'elevation_m', 'y', *TARGETS):
        if not np.allclose(_numeric(actual, name), _numeric(expected, name), atol=1e-9, rtol=0, equal_nan=True):
            raise ValueError('feature extraction altered source observations: '+name)


def evaluate(training_panel, external_panel, protocol, config, *, sampled_observations):
    development, _ = _prepare_panel(training_panel)
    if 'y' not in external_panel:
        raise ValueError('sampled panel must retain its primary analysis target')
    external, _ = _prepare_panel(external_panel)
    validate_binary(external, TARGETS)
    reconcile_sampled_panel(external, sampled_observations)
    site = protocol['site']
    if (set(external.station_id) != {site['station_id']} or set(external.region) != {site['region']}
            or set(external.year) != set(protocol['evaluation_years'])):
        raise ValueError('external identities or years differ from registered scope')
    if set(development.station_id) & set(external.station_id):
        raise ValueError('external station appears in the archived training input')
    if not external.y.equals(external[protocol['primary_target']]):
        raise ValueError('panel y does not match the registered primary external endpoint')
    for name in ('latitude', 'longitude', 'elevation_m'):
        if not np.isclose(external[name], site[name], atol=1e-8, rtol=0).all():
            raise ValueError('external geographic or instrument height mismatch: ' + name)
    if not (external.visibility_method.eq('I') & _boolean(external.height_query_supported, 'height_query_supported')).all():
        raise ValueError('external physical rows lack dated instrumental height support')
    train_features = _features(development, config)
    external.index = pd.RangeIndex(len(development), len(development)+len(external))
    external_features = _features(external, config)
    external['common_supported'] = _support(external, external_features)
    features = pd.concat([train_features, external_features])
    predictions, fits, tuning, memberships, domains = [], [], [], [], []
    for endpoint in ENDPOINTS:
        for case in CASES:
            train, eligible, selected = select_training(development, train_features, endpoint, case, config)
            expected = protocol['expected_training'][endpoint+'|'+case]
            if (len(train) != expected['n'] or int(train.y.sum()) != expected['positive']
                    or _training_hash(train) != expected['membership_sha256']):
                raise ValueError('training membership or endpoint counts changed: '+endpoint+'|'+case)
            fold_id = endpoint+'|'+case
            fitted, record, tuned = _fit_bundle(train, train_features, config, fold_id)
            fits.append(dict(record, case=case, training_endpoint=endpoint))
            tuning.extend(dict(row, case=case, training_endpoint=endpoint) for row in tuned)
            member = train[['station_id', 'region', 'slot', 'year', 'y', 'y_original_confirmed_fog']].copy()
            member['case'], member['training_endpoint'] = case, endpoint
            memberships.append(member)
            for feature in ALL_FEATURES:
                values = train_features.loc[train.index, feature]
                domains.append(dict(case=case, training_endpoint=endpoint, feature=feature,
                    n_train=len(train), minimum=float(values.min()), maximum=float(values.max()),
                    mean=float(values.mean()), std=float(values.std(ddof=0))))
            pred = _predict(external, train, features, fitted, 'new_site_2020_source_diagnostic', fold_id)
            pred['case'], pred['training_endpoint'] = case, endpoint
            pred['all_models_supported'] = pred.common_supported & np.isfinite(pred[list(PREDICTIONS)]).all(axis=1)
            if pred.station_seen_in_training.any():
                raise AssertionError('DWD site entered training')
            predictions.append(pred)
    predicted = pd.concat(predictions, ignore_index=True)
    global_mask = predicted.groupby(['station_id', 'slot']).all_models_supported.all()
    keys = pd.MultiIndex.from_frame(predicted[['station_id', 'slot']])
    predicted['global_prediction_support'] = global_mask.reindex(keys).to_numpy()
    metrics, coverage, pairs = score_tables(predicted, protocol, config)
    tables = {'predictions.csv.gz': predicted, 'fits.csv': pd.DataFrame(fits),
        'inner_tuning.csv': pd.DataFrame(tuning), 'training_membership.csv': pd.concat(memberships, ignore_index=True),
        'training_domains.csv': pd.DataFrame(domains), 'metrics.csv': metrics,
        'ascertainment.csv': coverage, 'paired_metrics.csv': pairs}
    summary = dict(status='new_site_diagnostic_evaluated', release_ready=False, final_refit=False,
        n_external_input=len(external), n_external_physical_supported=int(external.common_supported.sum()),
        n_global_prediction_supported=int(global_mask.sum()),
        primary_year=2020, primary_target=protocol['primary_target'], primary_comparison=protocol['primary_comparison'],
        fitting='Archived1995/2015 only; unchanged helpers/settings; allDWD outcomes excluded from fitting/tuning',
        quality_amendment=protocol['quality_amendment'], endpoint_caveat=protocol['interpretation'],
        full_calendar_prediction=False, forest_canopy_truth=False, validated_90m_resolution=False,
        uncertainty=protocol['bootstrap'], sampled_site_not_unseen_regions=True,
        original_fog_labels_overwritten=False, model_artifacts_saved=False)
    return tables, summary


def write_tables(out, tables, summary):
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    for name, frame in tables.items():
        frame.to_csv(out/name, index=False, compression={'method': 'gzip', 'mtime': 0} if name.endswith('.gz') else None)
    summary['output_sha256'] = {name: sha256_file(out/name) for name in tables}
    (out/'summary.json').write_text(json.dumps(_json_safe(summary), indent=2, allow_nan=False)+'\n')


def physical_probe(protocol, out):
    """Check the declared measurement height without opening observation values."""
    from kiri.mci_features import collocate_profiles
    from kiri.mci_thermodynamics import hybrid_pressure, THERMODYNAMIC_FIELDS
    from scripts.mci_era5 import Source, valid_columns
    site = protocol['site']; out = Path(out); out.mkdir(parents=True, exist_ok=True)
    stamp = pd.Timestamp('2020-01-01', tz='UTC')
    report = dict(status='incomplete', slot=stamp.isoformat(), site=site,
        purpose='Declared-height physical support only, not model skill or a sensor-coordinate survey',
        observation_values_read=False, release_ready=False)
    source = None
    try:
        source = Source(thermodynamics=True)
        reference = hybrid_pressure([101325.], source.hybrid_a, source.hybrid_b, [136, 137])[:, 0]
        if not np.allclose(reference, [100953.63, 101204.94], atol=.02, rtol=0):
            raise ValueError('hybrid coefficients differ from published L137 reference')
        ids = np.unique(mci.bilinear_corners([site['longitude']], [site['latitude']])[0])
        fields = source.fetch_features(stamp, ids)
        values = collocate_profiles([site['longitude']], [site['latitude']], [site['elevation_m']], ids, **fields)
        sampled = pd.DataFrame(values)
        thermal = fields['thermodynamics']; pressure = thermal['pressure_pa']
        pressure_ok = bool((np.isfinite(pressure) & (pressure > 0) & (pressure <= 120000)).all()
                           and (np.diff(pressure, axis=0) > 0).all())
        thermal_ok = bool(all(np.isfinite(thermal[name]).all() for name in THERMODYNAMIC_FIELDS))
        core_ok = bool(valid_columns(fields['h'], fields['c'], fields['precip_mm_h']).all())
        supported = bool((sampled.thermodynamic_supported.astype(bool)
                          & sampled.thermodynamic_below_ground_weight.eq(0)).all())
        report.update(pressure_valid=pressure_ok, thermal_finite=thermal_ok,
            core_valid=core_ok, physically_supported=supported, source=source.thermodynamic_metadata,
            points=json.loads(sampled.to_json(orient='records', double_precision=12)))
        if not (pressure_ok and thermal_ok and core_ok and supported):
            raise ValueError('declared site lacks complete physical support')
        report['status'] = 'complete'
    except Exception as exc:
        report['error'] = repr(exc)
        raise
    finally:
        if source is not None:
            source.close()
        (out/'probe.json').write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    p = sub.add_parser('sample'); p.add_argument('--source', type=Path, required=True)
    p.add_argument('--source-summary', type=Path, required=True)
    p.add_argument('--protocol', type=Path, required=True); p.add_argument('--out', type=Path, required=True)
    p = sub.add_parser('evaluate'); p.add_argument('--training-panel', type=Path, required=True)
    p.add_argument('--external-panel', type=Path, required=True); p.add_argument('--protocol', type=Path, required=True)
    p.add_argument('--sample-observations', type=Path, required=True)
    p.add_argument('--sampling-summary', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p = sub.add_parser('probe'); p.add_argument('--protocol', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    args = parser.parse_args(argv); protocol = load_protocol(args.protocol)
    if args.command == 'sample':
        receipt = json.loads(args.source_summary.read_text())
        receipt_hashes = verify_source_receipt(receipt, args.source)
        source = pd.read_csv(args.source, dtype={'station_id': str, 'source_station_id': str}, low_memory=False)
        obs, slots, coverage, report = sample(source, protocol)
        report.update(protocol_sha256=sha256_file(args.protocol), source_sha256=sha256_file(args.source),
            source_receipt_sha256=sha256_file(args.source_summary), source_provenance_hashes=receipt_hashes)
        write_tables(args.out, {'observations.csv': obs, 'calendar_slots.csv.gz': slots,
                               'calendar_coverage.csv': coverage}, report)
    elif args.command == 'probe':
        report = physical_probe(protocol, args.out)
    else:
        if sha256_file(args.training_panel) != protocol['training_panel_sha256']:
            raise ValueError('training panel differs from the registered archive')
        path = ROOT/'config/mci_transfer_protocol.json'
        if sha256_file(path) != protocol['training_protocol_sha256']:
            raise ValueError('frozen model settings changed')
        config = config_from_protocol(json.loads(path.read_text()))
        train = pd.read_csv(args.training_panel, dtype={'station_id': str, 'visibility_qc': str})
        external = pd.read_csv(args.external_panel, dtype={'station_id': str})
        sampling = json.loads(args.sampling_summary.read_text())
        if (sampling['protocol_sha256'] != sha256_file(args.protocol)
                or sampling['output_sha256']['observations.csv'] != sha256_file(args.sample_observations)):
            raise ValueError('sample observation ledger or its registered protocol changed')
        if sampling.get('source_provenance_hashes') != source_receipt_hashes():
            raise ValueError('sample source provenance changed after normalization')
        observations = pd.read_csv(args.sample_observations, dtype={'station_id': str})
        if len(observations) != sampling['n_feature_input']:
            raise ValueError('sample observation ledger count changed')
        tables, report = evaluate(train, external, protocol, config, sampled_observations=observations)
        report.update(protocol_sha256=sha256_file(args.protocol), training_panel_sha256=sha256_file(args.training_panel),
                      external_panel_sha256=sha256_file(args.external_panel),
                      sampling_summary_sha256=sha256_file(args.sampling_summary),
                      sample_observations_sha256=sha256_file(args.sample_observations))
        write_tables(args.out, tables, report)
    print(json.dumps({key: report[key] for key in ('status', 'release_ready')}))


if __name__ == '__main__':
    main()
