"""Acquire official Swiss fog-day observations for a source consistency audit.

This is a daily occurrence series, NOT time-resolved forest immersion labels.
JUN and SAE are fixed before outcome inspection. All source URLs are discovered
from the official STAC collection/items, and advertised SHA256 hashes are checked.
Missing fog fields and days outside the source inventory remain unknown.

Example:
  python -m scripts.mci_meteoswiss --out results/mci_meteoswiss
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import io
import json
from pathlib import Path
from urllib.parse import urlparse

import numpy as np
import pandas as pd
import requests

COLLECTION_ID = 'ch.meteoschweiz.ogd-obs'
COLLECTION_URL = 'https://data.geo.admin.ch/api/stac/v1/collections/' + COLLECTION_ID
FIXED_STATIONS = {'JUN': '06730099999', 'SAE': '06680099999'}
DEFAULT_YEARS = (1995, 2005, 2015, 2018, 2019, 2020)
FOG_PARAMETER = 'w5p002d0'
SCOPE = 'daily_fog_occurrence_at_any_visual_observation_not_hourly_immersion'
REFERENCES = {
    'collection_documentation': 'https://opendatadocs.meteoswiss.ch/a-data-groundbased/a8-meteorological-visual-observations',
    'format_time_missing': 'https://opendatadocs.meteoswiss.ch/general/download',
    'fog_day_definition': 'https://www.meteoswiss.admin.ch/dam/jcr%3Aa06df83d-2809-409b-be10-69729b670594/meteoSchweiz_fachbericht-266.pdf',
}


def sha(payload):
    return hashlib.sha256(payload).hexdigest()


def write_json(path, obj):
    Path(path).write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + '\n')


def checked_url(url):
    parsed = urlparse(url)
    if (parsed.scheme != 'https' or parsed.netloc != 'data.geo.admin.ch'
            or not (parsed.path == '/api/stac/v1/collections/' + COLLECTION_ID
                or parsed.path.startswith('/api/stac/v1/collections/' + COLLECTION_ID + '/')
                or parsed.path.startswith('/' + COLLECTION_ID + '/'))):
        raise ValueError('source URL is outside the documented official collection')
    return url


def advertised_sha(asset):
    value = asset.get('file:checksum', '')
    if len(value) != 68 or not value.startswith('1220'):
        raise ValueError('asset lacks an explicit SHA256 STAC multihash')
    try:
        int(value, 16)
    except ValueError as exc:
        raise ValueError('invalid asset SHA256 multihash') from exc
    return value[4:].lower()


def acquire(url, path, *, expected_sha=None, offline=False, session=None):
    """Reuse a verified snapshot or atomically cache a normal public download."""
    checked_url(url)
    path = Path(path)
    metadata_path = path.with_suffix(path.suffix + '.metadata.json')
    if path.exists():
        payload = path.read_bytes()
        if not metadata_path.exists():
            raise ValueError('cached source has no provenance sidecar')
        record = json.loads(metadata_path.read_text())
        if record.get('url') != url or record.get('sha256') != sha(payload):
            raise ValueError('cached source differs from its URL or SHA256 provenance')
        from_cache = True
    else:
        if offline:
            raise FileNotFoundError('offline snapshot is missing ' + path.name)
        client = session or requests.Session()
        with client.get(url, timeout=(10, 45), stream=True) as response:
            response.raise_for_status()
            checked_url(response.url)
            if response.status_code != 200:
                raise ValueError('source download is not a complete HTTP 200 response')
            pieces, size = [], 0
            for piece in response.iter_content(256 * 1024):
                size += len(piece)
                if size > 20 * 1024 * 1024:
                    raise ValueError('source exceeds the 20 MB per-file acquisition limit')
                pieces.append(piece)
            payload = b''.join(pieces)
            record = dict(url=url, final_url=response.url, status_code=200, bytes=len(payload),
                sha256=sha(payload), retrieved_utc=datetime.now(timezone.utc).isoformat(),
                content_type=response.headers.get('Content-Type'), etag=response.headers.get('ETag'))
        from_cache = False
    if expected_sha is not None and sha(payload) != expected_sha:
        raise ValueError('source content does not match the STAC advertised SHA256')
    if not from_cache:
        path.parent.mkdir(parents=True, exist_ok=True)
        part = path.with_suffix(path.suffix + '.partial')
        part.write_bytes(payload)
        part.replace(path)
        write_json(metadata_path, record)
    return payload, dict(record, from_cache=from_cache, expected_sha256=expected_sha,
                         advertised_checksum_verified=expected_sha is not None)


def read_csv(payload):
    # Explicit official encoding; do not infer UTF-8 or convert blanks to zeros.
    return pd.read_csv(io.BytesIO(payload), sep=';', encoding='cp1252', dtype=str,
                       keep_default_na=False, low_memory=False)


def fog_inventory(inventory, station):
    rows = inventory.loc[inventory.station_abbr.eq(station)
                         & inventory.parameter_shortname.eq(FOG_PARAMETER)]
    if len(rows) != 1:
        raise ValueError('expected one authoritative fog-day inventory period per station')
    row = rows.iloc[0]
    start = pd.to_datetime(row['data_since'], format='%d.%m.%Y %H:%M', utc=True)
    end = pd.to_datetime(row['data_till'], format='%d.%m.%Y %H:%M', utc=True) if row['data_till'] else None
    if end is not None and end < start:
        raise ValueError('invalid fog inventory date interval')
    return start, end, row.to_dict()


def normalise_daily(raw, *, station, years, source_sha256, inventory):
    required = {'station_abbr', 'reference_timestamp', FOG_PARAMETER}
    if not required <= set(raw):
        raise ValueError('daily source lacks station, date or explicit fog-day parameter')
    if set(raw.station_abbr) != {station}:
        raise ValueError('daily source station identity mismatch')
    times = pd.to_datetime(raw.reference_timestamp, format='%d.%m.%Y %H:%M', utc=True, errors='raise')
    if times.isna().any() or not (times == times.dt.normalize()).all():
        raise ValueError('daily source must have nonmissing midnight UTC reference timestamps')
    if times.duplicated().any():
        raise ValueError('duplicate daily source timestamps')
    if not raw[FOG_PARAMETER].isin(['', '0', '1']).all():
        raise ValueError('fog-day value must be an official binary token or blank')
    start, end, period_record = fog_inventory(inventory, station)
    within = times.ge(start) & (True if end is None else times.le(end))
    if (raw[FOG_PARAMETER].ne('') & ~within).any():
        raise ValueError('known fog-day value occurs outside its published inventory period')
    selected = raw.assign(day_start_utc=times).loc[times.dt.year.isin(years)].copy()
    index = pd.DatetimeIndex(sorted(t for year in sorted(set(years))
        for t in pd.date_range(f'{year}-01-01', f'{year}-12-31', freq='D', tz='UTC')))
    source = selected.set_index('day_start_utc').reindex(index)
    present = source.station_abbr.notna()
    token = source[FOG_PARAMETER].fillna('')
    result = pd.DataFrame(dict(station_abbr=station, noaa_station_id=FIXED_STATIONS[station],
        day_start_utc=index, reference_timestamp_raw=source.reference_timestamp.fillna('').to_numpy(),
        source_daily_row_present=present.to_numpy(), fog_day_raw=token.to_numpy(),
        fog_day=pd.to_numeric(token.where(token.ne('')), errors='raise').to_numpy(),
        within_fog_inventory_period=(index >= start) & (True if end is None else index <= end),
        source_sha256=source_sha256, temporal_scope=SCOPE))
    result['fog_status'] = np.select([~result.source_daily_row_present, result.fog_day.eq(1), result.fog_day.eq(0)],
        ['missing_daily_row', 'observed_fog_day', 'observed_nonfog_day'], default='missing_fog_field')
    result['year'] = result.day_start_utc.dt.year
    result['month'] = result.day_start_utc.dt.month
    return result, period_record


def run(args):
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    cache = Path(args.cache) if args.cache else out/'source'
    years = tuple(sorted(set(args.years)))
    if not years or min(years) < 1882 or max(years) > 2025:
        raise ValueError('choose completed historical years between 1882 and 2025')
    plan = dict(stations=FIXED_STATIONS, years=list(years), station_selection='JUN and SAE fixed before outcome inspection',
        collection=COLLECTION_URL, parameter=FOG_PARAMETER, target=SCOPE,
        no_hourly_label_conversion=True, no_station_coordinate_override=True, no_model_fitting=True,
        intended_use='Originating-agency fog-day availability and NOAA source consistency, not independent canopy truth')
    write_json(out/'plan.json', plan)
    ledger = []
    with requests.Session() as session:
        session.headers['User-Agent'] = 'Kiri-MCI-MeteoSwiss-source-audit/1.0'
        def fetch(url, name, expected=None):
            payload, record = acquire(url, cache/name, expected_sha=expected, offline=args.offline, session=session)
            ledger.append(dict(record, local_name=name))
            return payload
        collection = json.loads(fetch(COLLECTION_URL, 'collection.json'))
        if collection.get('id') != COLLECTION_ID:
            raise ValueError('STAC collection identity mismatch')
        metadata = {}
        for kind in ('stations', 'parameters', 'datainventory'):
            name = f'ogd-obs_meta_{kind}.csv'
            asset = collection['assets'][name]
            metadata[kind] = read_csv(fetch(asset['href'], name, advertised_sha(asset)))
        parameter = metadata['parameters'].loc[metadata['parameters'].parameter_shortname.eq(FOG_PARAMETER)]
        if len(parameter) != 1 or parameter.iloc[0].parameter_granularity != 'D' or parameter.iloc[0].parameter_unit != 'y/n':
            raise ValueError('source no longer defines the selected variable as daily binary fog occurrence')
        url = next(l['href'] for l in collection['links'] if l['rel'] == 'items')
        items, seen, page = {}, set(), 0
        while url is not None:
            if url in seen or page >= 30:
                raise ValueError('cyclic or excessive STAC item pagination')
            seen.add(url)
            response = json.loads(fetch(url, f'items_{page}.json'))
            for item in response['features']:
                if item.get('collection') != COLLECTION_ID or item['id'] in items:
                    raise ValueError('ambiguous STAC item identity')
                items[item['id']] = item
            url = next((l['href'] for l in response.get('links', []) if l['rel'] == 'next'), None)
            page += 1
        tables, stations = [], []
        for station in FIXED_STATIONS:
            item = items.get(station.lower())
            if item is None:
                raise ValueError('preselected station is absent from the official item inventory')
            name = f'ogd-obs_{station.lower()}_d_historical.csv'
            asset = item['assets'][name]
            payload = fetch(asset['href'], name, advertised_sha(asset))
            raw = read_csv(payload)
            table, period = normalise_daily(raw, station=station, years=years,
                source_sha256=sha(payload), inventory=metadata['datainventory'])
            tables.append(table)
            current = metadata['stations'].loc[metadata['stations'].station_abbr.eq(station)]
            if len(current) != 1 or current.iloc[0].station_wigos_id != '0-20000-0-' + FIXED_STATIONS[station][:5]:
                raise ValueError('current station identity does not match the fixed WMO mapping')
            stations.append(dict(station_abbr=station, noaa_station_id=FIXED_STATIONS[station],
                current_metadata=current.iloc[0].to_dict(), fog_inventory=period,
                historical_coordinate_epoch_verified=False, applied_to_model_coordinates=False,
                source_rows=len(raw), selected_rows=int(table.source_daily_row_present.sum()),
                advertised_asset_url=asset['href'], source_sha256=sha(payload)))
    daily = pd.concat(tables, ignore_index=True)
    daily.to_csv(out/'daily_fog.csv', index=False)
    coverage = daily.assign(known=daily.fog_day.notna(), fog=daily.fog_day.eq(1), nonfog=daily.fog_day.eq(0)).groupby(
        ['station_abbr','year'], as_index=False).agg(expected_days=('day_start_utc','size'),
        source_daily_rows=('source_daily_row_present','sum'), fog_days_known=('known','sum'),
        fog_days=('fog','sum'), nonfog_days=('nonfog','sum'), inventory_days=('within_fog_inventory_period','sum'))
    coverage['unknown_fog_days'] = coverage.expected_days-coverage.fog_days_known
    coverage.to_csv(out/'coverage.csv',index=False)
    write_json(out/'station_metadata.json', stations)
    write_json(out/'acquisition_ledger.json', ledger)
    summary = dict(status='official_daily_fog_series_acquired', release_ready=False, scope=SCOPE,
        source_attribution='Source: MeteoSwiss', license=collection.get('license'), references=REFERENCES,
        daily_rows=len(daily), requested_years=list(years), stations=list(FIXED_STATIONS),
        hourly_fog_labels_acquired=0, direct_forest_immersion_labels_acquired=0,
        external_model_validation_executed=False, raw_daily_files_retained=True,
        source_field=parameter.iloc[0].to_dict(), format='Windows-1252, semicolon-separated; empty fields missing',
        timestamp_meaning='UTC reference timestamp at start of daily interval; not an actual fog observation time',
        fog_day_meaning='One or more reported fog occurrences during the calendar day; does not encode fog duration or full-day occupancy',
        per_observation_ww_visibility_qc_available=False,
        daily_to_hourly_conversion_allowed=False, historical_coordinate_override_allowed=False,
        source_files=len(ledger), all_advertised_checksums_verified=all(r['advertised_checksum_verified'] for r in ledger if r['expected_sha256']),
        coverage=coverage.to_dict('records'), daily_sha256=sha((out/'daily_fog.csv').read_bytes()))
    write_json(out/'summary.json', summary)
    print(json.dumps({k:summary[k] for k in ['status','daily_rows','hourly_fog_labels_acquired','external_model_validation_executed']}))
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', required=True)
    parser.add_argument('--cache')
    parser.add_argument('--offline', action='store_true')
    parser.add_argument('--years', type=int, nargs='+', default=DEFAULT_YEARS)
    run(parser.parse_args())


if __name__ == '__main__':
    main()
