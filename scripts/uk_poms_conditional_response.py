"""V0.46 pinned PoMS conditional response analysis; aggregate outputs only."""
import argparse
import concurrent.futures
import hashlib
import json
import os
import pathlib
import platform
import subprocess
import tempfile

import numpy as np
import pandas as pd
import scipy

from kiri.poms_count_support import prepare
from kiri.poms_model_inputs import modeling_inputs
from kiri.poms_temporal_support import attach_exposure, summarize_temporal_support
from scripts.global_visibility import session
from scripts.uk_poms_inventory import MEMBER_SHA, UID, URL
from scripts.uk_poms_temporal_support import (
    PRIOR_SHA, WEATHER_SHA, fetch_job, frozen_geometry, legacy_counts,
    load_release, weather_jobs,
)
from scripts.uk_standardized_survey_inventory import acquire

PLAN_COMMIT = '51572e5a43948dd4c17871ad5638f552ad8acc00'
PLAN_SHA = '45b2709b12066daaeb5ea72eedbcf3042c5e4d167478a9c0209152424d43bc9f'
TEMPORAL_SHA = '01dbe145db80f00e9bcb1609dbdae68851f506955912f447d69cb88fbd4bf4e6'
LEDGER_SHA = 'f9838cb61ae118e05a6a5ae600c057099270985ef21480ffdd5e9631d9fa178e'
CODE_PATHS = (
    'kiri/poms_count_support.py', 'kiri/poms_model_inputs.py',
    'kiri/poms_temporal_support.py', 'kiri/poms_weather.py',
    'kiri/poms_conditional_poisson.py', 'kiri/poms_response.py',
    'scripts/uk_poms_conditional_response.py', 'scripts/uk_poms_temporal_support.py',
    'scripts/uk_poms_inventory.py', 'scripts/global_visibility.py',
    'scripts/uk_pair_capacity_ceiling.py', 'scripts/uk_monitoring_fog.py',
)


def checked_bytes(path, expected):
    raw = pathlib.Path(path).read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected:
        raise ValueError('pinned input hash changed: ' + pathlib.Path(path).name)
    return raw


def assert_replay(actual, expected, location='aggregate'):
    """Exact keys/counts, allowing only numeric roundoff in floating summaries."""
    bad = False
    if isinstance(expected, dict):
        if not isinstance(actual, dict) or set(actual) != set(expected):
            bad = True
        else:
            for key in expected:
                assert_replay(actual[key], expected[key], location + '.' + str(key))
    elif isinstance(expected, list):
        if not isinstance(actual, list) or len(actual) != len(expected):
            bad = True
        else:
            for i, (a, b) in enumerate(zip(actual, expected)):
                assert_replay(a, b, location + '.' + str(i))
    elif isinstance(expected, float):
        bad = not isinstance(actual, (float, int)) or not np.isfinite(actual) or not np.isclose(actual, expected, rtol=1e-12, atol=1e-12)
    else:
        bad = type(actual) is not type(expected) or actual != expected
    if bad:
        raise ValueError('historical aggregate replay differs: ' + location)


def checked_hourly(got, previous):
    """Require every previously pinned raw weather object, not a partial set."""
    if previous.duplicated(['station', 'year']).any():
        raise ValueError('duplicate archived weather key')
    expected = {(str(r.station), int(r.year)): (r.source_sha256, legacy_flag(r.legacy_six_hour_replayed))
                for r in previous.itertuples()}
    hourly = {}
    for row, series in got:
        key = (str(row['station']), int(row['year']))
        if key in hourly or key not in expected:
            raise ValueError('weather key roster changed or duplicated')
        if series is None or row.get('status') != 'acquired_geometry_checked':
            raise ValueError('pinned weather object unavailable or metadata check failed')
        if row.get('source_sha256') != expected[key][0]:
            raise ValueError('V0.45 raw weather SHA256 changed')
        if legacy_flag(row.get('legacy_six_hour_replayed')) != expected[key][1]:
            raise ValueError('V0.45 historical six-hour overlap roster changed')
        hourly[key] = series
    if set(hourly) != set(expected):
        raise ValueError('incomplete pinned weather roster')
    return hourly


def legacy_flag(value):
    if value is None or pd.isna(value):
        return None
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if value in ('True', 'False'):
        return value == 'True'
    raise ValueError('invalid historical six-hour replay flag')


def write_json(path, value):
    path = pathlib.Path(path)
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def initialize_output(path):
    """Invalidate an earlier success before any import, input check or fit."""
    out = pathlib.Path(path)
    out.mkdir(parents=True, exist_ok=True)
    (out / 'model_specification.json').unlink(missing_ok=True)
    write_json(out / 'summary.json', dict(status='incomplete_preflight', analysis_available=False))
    return out


def code_provenance():
    root = pathlib.Path(__file__).resolve().parents[1]
    commit = os.environ.get('GITHUB_SHA')
    if not commit:
        commit = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=root, text=True).strip()
    return dict(commit=commit,
                file_sha256={p: hashlib.sha256((root / p).read_bytes()).hexdigest() for p in CODE_PATHS},
                versions=dict(python=platform.python_version(), numpy=np.__version__,
                              pandas=pd.__version__, scipy=scipy.__version__))


def run(args):
    out = initialize_output(args.out)
    # Lazy import lets source-pin tests run independently of the model runner.
    from kiri.poms_response import analyze
    checked_bytes(args.plan, PLAN_SHA)
    prior = json.loads(checked_bytes(args.prior_count, PRIOR_SHA))
    previous = json.loads(checked_bytes(args.prior_temporal, TEMPORAL_SHA))
    checked_bytes(args.prior_weather_ledger, LEDGER_SHA)
    old_ledger = pd.read_csv(args.prior_weather_ledger, dtype={'station': str})
    if len(old_ledger) != 38 or previous['acquisition']['acquired'] != 38:
        raise ValueError('V0.45 weather roster count changed')
    roster_path = pathlib.Path(args.weather) / 'expanded_weather_stations.csv'
    checked_bytes(roster_path, WEATHER_SHA)
    roster = pd.read_csv(roster_path, dtype={'station': str})
    specification = dict(status='frozen_before_response_fitting', plan_commit=PLAN_COMMIT,
                         plan_sha256=PLAN_SHA, count_evidence_sha256=PRIOR_SHA,
                         temporal_evidence_sha256=TEMPORAL_SHA,
                         weather_ledger_sha256=LEDGER_SHA, weather_roster_sha256=WEATHER_SHA,
                         plan_only=bool(args.plan_only), implementation=code_provenance())
    write_json(out / 'model_specification.json', specification)
    with tempfile.TemporaryDirectory() as temporary:
        source = pathlib.Path(args.poms_zip) if args.poms_zip else pathlib.Path(temporary) / 'poms.zip'
        if args.poms_zip:
            if source.stat().st_size > 100_000_000:
                raise ValueError('PoMS archive byte cap')
            archive = dict(url=URL, bytes=source.stat().st_size,
                           sha256=hashlib.sha256(source.read_bytes()).hexdigest())
        else:
            archive = acquire(session(), URL, source, 100_000_000)
        tables, attribution = load_release(source)
        prepared, counts = prepare(tables['samples'], tables['insects'], tables['flowers'])
        assert_replay(counts, prior['counts'], 'V0.44_counts')
        samples, input_audit = modeling_inputs(prepared, tables['insects'], tables['flowers'])
        mapped = frozen_geometry(samples, roster, prior)
        jobs = weather_jobs(mapped[10], roster)
        if {(s['station'], y) for s, y in jobs} != set(zip(old_ledger.station, old_ledger.year)):
            raise ValueError('acquisition plan changed from V0.45')
        cache = pathlib.Path(args.weather_cache) if args.weather_cache else pathlib.Path(temporary) / 'weather'
        cache.mkdir(parents=True, exist_ok=True)
        legacy = legacy_counts(args.weather, args.historical, args.original)
        got = []
        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as executor:
            for item in executor.map(lambda job: fetch_job(job, cache, legacy), jobs):
                got.append(item)
                if len(got) % 10 == 0 or len(got) == len(jobs):
                    print('POMS_RESPONSE_WEATHER ' + json.dumps(dict(completed=len(got), planned=len(jobs))), flush=True)
        hourly = checked_hourly(got, old_ledger)
        legacy_replays = sum(r.get('legacy_six_hour_replayed') is True for r, q in got)
        if legacy_replays != 19:
            raise ValueError('historical six-hour replay count changed')
        attached = {radius: attach_exposure(mapped[radius], hourly) for radius in (5, 10)}
        historical_panels = [summarize_temporal_support(attached[r], r) for r in (5, 10)]
        assert_replay(historical_panels, previous['panels'], 'V0.45_support')
        print('POMS_RESPONSE_REPLAY ' + json.dumps(dict(source_counts=True, geometry=True,
              temporal_support=True, weather_raw_sha256_matches=len(hourly), legacy_six_hour_replays=legacy_replays)), flush=True)
        results = analyze(attached, fit=not args.plan_only)
        report = dict(status=results['status'], doi='10.5285/' + UID, attribution=attribution,
                      archive=archive, member_sha256=MEMBER_SHA, specification=specification,
                      replay=dict(source_counts=True, geometry=True, temporal_support=True,
                                  weather_raw_sha256_matches=len(hourly), legacy_six_hour_replays=legacy_replays),
                      input_audit=input_audit, analysis=results,
                      warning='Exact recorded Apis catch association only. Few independent sites, nominal trap positions, '
                              'unmeasured management and weather, and correlated/overdispersed catches limit interpretation. '
                              'No population-level p-value or confidence interval, no validated causal fog response, '
                              'no alternative lag or model rescue. Original six-pair spatial gate remains failed. '
                              'No raw or joined biological rows, site identifiers, dates by site or coordinates exported.')
        write_json(out / 'summary.json', report)
        print('POMS_RESPONSE_RESULT ' + json.dumps(dict(status=report['status'],
              plan_commit=PLAN_COMMIT, output='summary.json')), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    for key in ('weather', 'historical', 'original', 'out'):
        parser.add_argument('--' + key, required=True)
    parser.add_argument('--prior-count', default='results/evidence/poms_count_support_v044.json')
    parser.add_argument('--prior-temporal', default='results/evidence/poms_temporal_support_v045.json')
    parser.add_argument('--prior-weather-ledger', default='results/evidence/poms_temporal_weather_ledger_v045.csv')
    parser.add_argument('--plan', default='docs/INVERSE_SDM_V0_46_PLAN.md')
    parser.add_argument('--poms-zip')
    parser.add_argument('--weather-cache')
    parser.add_argument('--plan-only', action='store_true')
    run(parser.parse_args())
