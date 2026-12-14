"""Evaluate frozen MCI candidates at a separate external observation site.

Only the archived, supported and labelled 1995/2015 development rows enter
fitting, scaling or inner HGB selection. External labels and measured temperature
are used only after prediction. Daily block intervals describe one sampled site,
not uncertainty across regions, canopy immersion or a climate normal.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
from importlib.metadata import version
from itertools import combinations
import json
from pathlib import Path
import platform

import numpy as np
import pandas as pd

from kiri.mci_calibration import _json_safe, _numeric, _prepare_panel, _scores
from kiri.mci_transfer import (ALL_FEATURES, MODELS, THERMAL_SOURCES,
    _features, _fit_bundle, _predict, _support)
from scripts.mci_transfer import config_from_protocol, sha256_file


ROOT = Path(__file__).resolve().parents[1]
TRANSFER_PROTOCOL = ROOT / 'config/mci_transfer_protocol.json'
CASES = ('reference_frozen_training', 'exclude_alps_1995')
PREDICTIONS = tuple('p_' + model for model in MODELS)
ALIASES = {'lat': 'latitude', 'lon': 'longitude', 'z': 'elevation_m'}
STRATA = ('all', 'day', 'night', 'measured_temperature_above_0c',
          'measured_temperature_at_or_below_0c', 'measured_temperature_missing')


@dataclass
class ExternalResult:
    predictions: pd.DataFrame
    fits: pd.DataFrame
    tuning: pd.DataFrame
    metrics: pd.DataFrame
    paired_metrics: pd.DataFrame
    ascertainment: pd.DataFrame
    training_membership: pd.DataFrame
    training_domains: pd.DataFrame
    metadata: dict


def _settings(protocol):
    """Only prespecified analysis partitions may affect reporting, never fitting."""
    if protocol.get('protocol_id') != 'mci-external-zeppelin-1':
        raise ValueError('unrecognized external validation protocol')
    if protocol.get('development_years') != [1995, 2015] or protocol.get('models') != list(MODELS):
        raise ValueError('external protocol changed the frozen training years or candidate models')
    if protocol.get('primary_target') != 'y' or protocol.get('targets') not in (['y'], ['y', 'y_strict']):
        raise ValueError('unrecognized external targets')
    primary = int(protocol.get('primary_year', 2017))
    secondary = tuple(int(v) for v in protocol.get('secondary_years', [2016, 2015, 2018]))
    if primary in secondary or len(set(secondary)) != len(secondary):
        raise ValueError('external primary and secondary years must be disjoint')
    bootstrap = protocol.get('bootstrap', {})
    replicates = int(bootstrap.get('replicates', 2000))
    seed = int(bootstrap.get('random_state', 20261214))
    minimum = int(bootstrap.get('min_days', 10))
    if min(replicates, minimum) < 1:
        raise ValueError('invalid day bootstrap specification')
    cases = protocol.get('cases', list(CASES))
    if cases != list(CASES):
        raise ValueError('external analysis must retain both prespecified training cases')
    if sorted(set((primary,) + secondary)) != protocol.get('evaluation_years'):
        raise ValueError('external year partitions do not match the declared evaluation years')
    if (protocol.get('final_global_refit', False) or protocol.get('release_ready', False)
            or protocol.get('allow_external_label_training', False)
            or protocol.get('allow_outcome_based_source_or_time_selection', False)):
        raise ValueError('this evaluation does not create a final model or map')
    return primary, secondary, replicates, seed, minimum


def _prepare_external(panel):
    data = panel.copy()
    for alias, name in ALIASES.items():
        if alias in data:
            if name in data:
                a, b = (_numeric(data, c) for c in (alias, name))
                if not np.allclose(a, b, rtol=0, atol=1e-9, equal_nan=True):
                    raise ValueError(f'conflicting external coordinate columns: {alias}/{name}')
            else:
                data[name] = data[alias]
    prepared, _ = _prepare_panel(data)
    dated = prepared.loc[prepared.station_id.notna() & prepared.time.notna()]
    if dated.duplicated(['station_id', 'time']).any():
        raise ValueError('duplicate external station_id+actual observation time')
    if 'y_strict' in prepared:
        strict = _numeric(prepared, 'y_strict')
        if (prepared.y_strict.notna() & ~strict.isin([0., 1.])).any():
            raise ValueError('y_strict must be 0, 1, or missing')
        # A strict positive requires the author's positive label; a failed or
        # unassessed positive condition remains unknown, never a new negative.
        if ((strict.eq(1) & ~prepared.y.eq(1)) |
                (strict.eq(0) & ~prepared.y.eq(0))).any():
            raise ValueError('strict labels may narrow positives, not manufacture negatives')
        if (prepared.y.eq(0) & ~strict.eq(0)).any():
            raise ValueError('strict labels must preserve every primary negative')
        prepared['y_strict'] = strict
    prepared['observed_temperature_c'] = _numeric(prepared, 'observed_temperature_c')
    return prepared


def _require_physical_columns(panel):
    needed = set(THERMAL_SOURCES) | {'height_above_model_m', 'thermodynamic_supported',
                                    'thermodynamic_below_ground_weight'}
    missing = sorted(needed - set(panel))
    if missing:
        raise ValueError('missing external-transfer predictors: ' + ', '.join(missing))


def _stratum(group, name):
    if name == 'all':
        return group
    if name in ('day', 'night'):
        return group.loc[group.diel.eq(name)]
    measured = group.observed_temperature_c
    if name == 'measured_temperature_above_0c':
        return group.loc[measured.gt(0) & np.isfinite(measured)]
    if name == 'measured_temperature_at_or_below_0c':
        return group.loc[measured.le(0) & np.isfinite(measured)]
    if name == 'measured_temperature_missing':
        return group.loc[~np.isfinite(measured)]
    raise ValueError('unknown external stratum')


def _metric(part, target, prediction, clip):
    score = _scores(part[target], part[prediction], clip)
    bins = part.groupby(['station_id', 'month', 'diel'], dropna=False).agg(
        observed=(target, 'mean'), predicted=(prediction, 'mean'))
    score['station_month_diel_mae'] = (float((bins.predicted - bins.observed).abs().mean())
                                      if len(bins) else np.nan)
    score['n_station_month_diel_bins'] = len(bins)
    return score


def paired_day_intervals(part, *, target, replicates=2000, seed=20261214, min_days=10):
    """Resample complete UTC nominal days and retain all rows inside each draw."""
    pairs = list(combinations(MODELS, 2))
    if part.empty:
        return {pair: (np.nan, np.nan, 0) for pair in pairs}
    # Errors and counts are sufficient statistics for drawing whole blocks.
    day = part.slot.dt.normalize()
    errors = pd.DataFrame({model: (part['p_' + model] - part[target]) ** 2
                           for model in MODELS}, index=part.index)
    errors['day'] = day
    grouped = errors.groupby('day', sort=True)
    sums, counts = grouped[list(MODELS)].sum(), grouped.size().to_numpy()
    ndays = len(sums)
    if ndays < min_days:
        return {pair: (np.nan, np.nan, ndays) for pair in pairs}
    draws = np.random.default_rng(seed).integers(0, ndays, size=(replicates, ndays))
    denominator = counts[draws].sum(axis=1)
    result = {}
    for a, b in pairs:
        delta = (sums[b] - sums[a]).to_numpy()
        boot = delta[draws].sum(axis=1) / denominator
        lo, hi = np.quantile(boot, [.025, .975])
        result[a, b] = (float(lo), float(hi), ndays)
    return result


def _score_tables(predictions, config, protocol):
    primary, secondary, reps, seed, minimum = _settings(protocol)
    years = (primary,) + secondary
    targets = protocol['targets']
    metrics, pairs, coverage = [], [], []
    for case, all_rows in predictions.groupby('case', sort=False):
        for target in targets:
            periods = [('primary_' + str(primary), 'primary_external_year', (primary,))]
            periods += [('secondary_' + str(y), 'secondary_year_diagnostic', (y,)) for y in secondary]
            periods += [('pooled_declared_years', 'pooled_diagnostic', years)]
            for period, role, selected_years in periods:
                period_rows = all_rows.loc[all_rows.year.isin(selected_years)]
                for stratum in STRATA:
                    sub = _stratum(period_rows, stratum)
                    known = sub[target].notna()
                    mask = known & sub.all_models_supported
                    matched = sub.loc[mask]
                    count = dict(case=case, target=target, period=period, role=role,
                        case_role='reference' if case == CASES[0] else 'source_regime_sensitivity',
                        target_role='primary_label' if target == 'y' else 'strict_label_sensitivity',
                        stratum=stratum, n_input=len(sub), n_known=int(known.sum()),
                        n_unknown=int((~known).sum()), n_common_supported=int(sub.common_supported.sum()),
                        n_all_models_supported=int(sub.all_models_supported.sum()),
                        n_scored=len(matched), n_positive=int(matched[target].sum()),
                        n_negative=int(len(matched) - matched[target].sum()),
                        n_stations=int(matched.station_id.nunique()),
                        n_utc_sampled_days=int(matched.slot.dt.normalize().nunique()),
                        n_extrapolated_rows=int(matched.n_extrapolated_features.gt(0).sum()))
                    coverage.append(dict(count,
                        input_positive=int(sub[target].sum()),
                        known_label_frequency=float(sub[target].mean()) if known.any() else np.nan,
                        lower_frequency_input_rows=float(sub[target].sum() / len(sub)) if len(sub) else np.nan,
                        upper_frequency_input_rows=float((sub[target].sum() + (~known).sum()) / len(sub)) if len(sub) else np.nan))
                    scores = {}
                    for model in MODELS:
                        scores[model] = _metric(matched, target, 'p_' + model, config.probability_clip)
                        metrics.append(dict(count, model=model, **scores[model]))
                    intervals = paired_day_intervals(matched, target=target, replicates=reps,
                                                     seed=seed, min_days=minimum)
                    for a, b in combinations(MODELS, 2):
                        lo, hi, ndays = intervals[a, b]
                        row = dict(count, model_a=a, model_b=b,
                            brier_difference_day_bootstrap_lower=lo,
                            brier_difference_day_bootstrap_upper=hi,
                            bootstrap_n_days=ndays, bootstrap_replicates=reps,
                            bootstrap_seed=seed,
                            bootstrap_status='computed' if ndays >= minimum else 'fewer_than_minimum_days',
                            uncertainty_unit='whole UTC sampled day at one site; not region validation')
                        for metric in ('brier', 'log_loss', 'roc_auc', 'pr_auc', 'station_month_diel_mae'):
                            row[metric + '_a'] = scores[a][metric]
                            row[metric + '_b'] = scores[b][metric]
                            row[metric + '_b_minus_a'] = scores[b][metric] - scores[a][metric]
                        pairs.append(row)
    return pd.DataFrame(metrics), pd.DataFrame(pairs), pd.DataFrame(coverage)


def evaluate_external(training_panel, external_panel, *, protocol, config=None):
    """Fit each development-only case once, then predict every external row."""
    config = config or config_from_protocol(json.loads(TRANSFER_PROTOCOL.read_bytes()))
    if set(config.development_years) != {1995, 2015}:
        raise ValueError('external evaluation may train only on archived 1995/2015 rows')
    _settings(protocol)
    for panel in (training_panel, external_panel):
        _require_physical_columns(panel)
    development, _ = _prepare_panel(training_panel)
    external = _prepare_external(external_panel)
    if set(protocol['targets']) - set(external):
        raise ValueError('external panel lacks a declared target column')
    if not len(external):
        raise ValueError('external panel must retain at least one sampled row')
    overlap = set(development.station_id.dropna()) & set(external.station_id.dropna())
    if overlap:
        raise ValueError('external station IDs overlap archived training-panel stations: ' + ', '.join(sorted(overlap)))
    observed_stations = set(external.station_id.dropna())
    if len(observed_stations) != 1:
        raise ValueError('this protocol evaluates exactly one external site')
    site = protocol.get('site', {})
    if observed_stations != {site.get('station_id')} or set(external.region.dropna()) != {site.get('region')}:
        raise ValueError('external station identity differs from the prespecified site')
    for column in ('latitude', 'longitude', 'elevation_m'):
        known = external[column].dropna()
        if not np.isclose(known, float(site[column]), rtol=0, atol=1e-9).all():
            raise ValueError('external position differs from the prespecified site: ' + column)
    train_features = _features(development, config)
    development['common_supported'] = _support(development, train_features)
    # Separate index domains prevent external rows being addressed as training
    # rows by any of the reused helpers. External outcome columns never enter fit.
    external.index = pd.RangeIndex(len(development), len(development) + len(external))
    external_features = _features(external, config)
    external['common_supported'] = _support(external, external_features)
    external['label_known'] = external.y.notna()
    primary, secondary, _, _, _ = _settings(protocol)
    external['within_declared_external_years'] = external.year.isin((primary,) + secondary)
    train_eligible = (development.year.isin(config.development_years) & development.y.notna()
                      & development.common_supported)
    features = pd.concat([train_features, external_features])
    predictions, fit_rows, tuning_rows, memberships, domains = [], [], [], [], []
    expected = protocol.get('expected_training_rows', {})
    for case in CASES:
        excluded = development.region.eq('Alps') & development.year.eq(1995)
        selected = train_eligible & (~excluded if case == 'exclude_alps_1995' else True)
        train = development.loc[selected].copy()
        if case in expected and len(train) != int(expected[case]):
            raise ValueError(f'{case} training membership differs from the archived expected count')
        fitted, record, tuning = _fit_bundle(train, train_features, config, case)
        record['case'] = case
        record['n_archived_common_development'] = int(train_eligible.sum())
        record['n_case_excluded_training_rows'] = int((train_eligible & ~selected).sum())
        fit_rows.append(record)
        tuning_rows.extend(dict(r, case=case) for r in tuning)
        membership = development[['row_id', 'station_id', 'region', 'slot', 'year', 'y', 'common_supported']].copy()
        membership['case'] = case
        membership['development_common_known'] = train_eligible
        membership['selected_for_training'] = selected
        membership['case_excluded'] = train_eligible & ~selected
        memberships.append(membership)
        for name in ALL_FEATURES:
            values = train_features.loc[train.index, name]
            domains.append(dict(case=case, feature=name, n_train=len(train),
                minimum=float(values.min()), maximum=float(values.max()),
                mean=float(values.mean()), std=float(values.std(ddof=0))))
        pred = _predict(external, train, features, fitted, 'single_external_site', case)
        pred['case'] = case
        pred['all_models_supported'] = pred.common_supported & np.isfinite(pred[list(PREDICTIONS)]).all(axis=1)
        pred['score_eligible_y'] = pred.all_models_supported & pred.y.notna() & pred.within_declared_external_years
        if 'y_strict' in pred:
            pred['score_eligible_y_strict'] = (pred.all_models_supported & pred.y_strict.notna()
                                             & pred.within_declared_external_years)
        if pred.station_seen_in_training.any():
            raise AssertionError('external site was unexpectedly used for model fitting')
        predictions.append(pred)
    predicted = pd.concat(predictions, ignore_index=True)
    metrics, pairs, ascertainment = _score_tables(predicted, config, protocol)
    any_primary_scores = bool(metrics.loc[metrics.role.eq('primary_external_year'), 'n_scored'].gt(0).any())
    metadata = dict(status=('single_external_site_evaluated' if any_primary_scores
                            else 'no_matched_primary_external_support'), release_ready=False, final_refit=False,
        candidate_models=list(MODELS), cases=list(CASES), n_external_input=len(external),
        n_external_stations=len(observed_stations), external_station_ids=sorted(observed_stations),
        external_region_names=sorted(external.region.dropna().unique()),
        n_external_known_y=int(external.y.notna().sum()), n_external_unknown_y=int(external.y.isna().sum()),
        n_external_common_supported=int(external.common_supported.sum()),
        n_external_outside_declared_years=int((~external.within_declared_external_years).sum()),
        n_archived_input=len(development), n_archived_common_development=int(train_eligible.sum()),
        training_years=[1995, 2015], primary_year=primary, secondary_years=list(secondary),
        primary_target=protocol['primary_target'], target_names=protocol['targets'],
        site=protocol['site'], source_provenance=protocol.get('source'),
        reference_code_commit=protocol.get('reference_code_commit'),
        training_only_case_exclusion='Exclude Alps 1995 in sensitivity because of the documented observation-source concern; no external rows are removed.',
        fitting='Original transfer helpers, configuration and training-region inner selection; no external labels, measurements or outcomes in fit or tuning.',
        support='Every model metric uses the same known-label intersection of all five finite predictions.',
        target='Author cloud flag, conditional on source-observed scans and visibility, at one external Arctic mountain site.',
        strict_target='Upstream conservative label only; failed strict positives stay unknown and never become negatives.',
        measurement_temperature_use='Reporting strata only, never a predictor or fitting variable.',
        frequency_metric='Mean absolute error of station-month-diel frequencies among matched ascertainable sampled scans.',
        pairwise_sign='model_b minus model_a; negative Brier differences favor model_b',
        uncertainty='Whole UTC nominal sampled days; exploratory within-site intervals, not geographic or all-calendar uncertainty.',
        one_site_not_region_validation=True, forest_canopy_validation=False,
        no_global_map_refit=True, physical_feature_names=list(ALL_FEATURES),
        unknown_labels='Retained as NaN; supported unknown-label rows may receive predictions but never scores.',
        model_artifacts_saved=False)
    return ExternalResult(predicted, pd.DataFrame(fit_rows), pd.DataFrame(tuning_rows),
        metrics, pairs, ascertainment, pd.concat(memberships, ignore_index=True),
        pd.DataFrame(domains), metadata)


def write_result(result, out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    tables = {'predictions.csv.gz': result.predictions, 'fits.csv': result.fits,
        'inner_tuning.csv': result.tuning, 'metrics.csv': result.metrics,
        'paired_metrics.csv': result.paired_metrics, 'ascertainment.csv': result.ascertainment,
        'training_membership.csv': result.training_membership, 'training_domains.csv': result.training_domains}
    for name, frame in tables.items():
        frame.to_csv(out / name, index=False,
            compression={'method': 'gzip', 'mtime': 0} if name.endswith('.gz') else None)
    result.metadata['output_sha256'] = {name: sha256_file(out / name) for name in tables}
    result.metadata['primary_all_metrics'] = result.metrics.loc[
        result.metrics.role.eq('primary_external_year') & result.metrics.stratum.eq('all')
        & result.metrics.target.eq('y')].to_dict('records')
    result.metadata['strict_primary_year_metrics'] = result.metrics.loc[
        result.metrics.role.eq('primary_external_year') & result.metrics.stratum.eq('all')
        & result.metrics.target.eq('y_strict')].to_dict('records')
    (out / 'summary.json').write_text(json.dumps(_json_safe(result.metadata), indent=2,
                                                allow_nan=False) + '\n')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--training-panel', required=True, type=Path)
    parser.add_argument('--external-panel', required=True, type=Path)
    parser.add_argument('--protocol', required=True, type=Path)
    parser.add_argument('--out', required=True, type=Path)
    args = parser.parse_args(argv)
    protocol_bytes = args.protocol.read_bytes()
    protocol = json.loads(protocol_bytes)
    transfer_bytes = TRANSFER_PROTOCOL.read_bytes()
    config = config_from_protocol(json.loads(transfer_bytes))
    hashes = {'training_panel_sha256': sha256_file(args.training_panel),
              'external_panel_sha256': sha256_file(args.external_panel),
              'protocol_sha256': hashlib.sha256(protocol_bytes).hexdigest(),
              'transfer_protocol_sha256': hashlib.sha256(transfer_bytes).hexdigest()}
    expected = protocol.get('training_panel_sha256')
    if not expected or hashes['training_panel_sha256'] != expected:
        raise ValueError('training panel does not match the frozen archived SHA256')
    if protocol.get('reference_protocol_sha256') != hashes['transfer_protocol_sha256']:
        raise ValueError('original transfer protocol SHA256 changed')
    training = pd.read_csv(args.training_panel, dtype={'station_id': 'string', 'region': 'string'})
    external = pd.read_csv(args.external_panel, dtype={'station_id': 'string', 'region': 'string'})
    result = evaluate_external(training, external, protocol=protocol, config=config)
    code_files = ['scripts/mci_external_evaluate.py', 'scripts/mci_transfer.py',
                  'kiri/mci_transfer.py', 'kiri/mci_calibration.py']
    result.metadata.update(hashes)
    result.metadata.update(protocol_id=protocol.get('protocol_id'),
        input_files={'training_panel': args.training_panel.name, 'external_panel': args.external_panel.name},
        code_sha256={name: sha256_file(ROOT / name) for name in code_files},
        environment={'python': platform.python_version(),
                     **{name: version(name) for name in ['numpy', 'pandas', 'scikit-learn', 'scipy', 'joblib']}})
    write_result(result, args.out)
    (args.out / 'protocol.json').write_bytes(protocol_bytes)
    (args.out / 'transfer_protocol.json').write_bytes(transfer_bytes)
    print(json.dumps({key: result.metadata[key] for key in ['status', 'n_external_input',
        'n_external_known_y', 'n_external_common_supported', 'n_archived_common_development',
        'release_ready']}, indent=2))


if __name__ == '__main__':
    main()
