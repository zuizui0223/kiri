"""Read back the corrected cloud/terrain product and its embedded viewer values."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re

import numpy as np

from kiri.mci_diel_products import CORRECTED


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def arrays(path):
    with np.load(path, allow_pickle=False) as archive:
        return {k: archive[k] for k in archive.files}


def verify(root, previous_cloud, previous_terrain, output):
    import rasterio
    root, previous_cloud, previous_terrain, output = map(Path, (root, previous_cloud, previous_terrain, output))
    document = (root/'viewer.html').read_text()
    match = re.search(r'<script id="kiri-data" type="application/json">(.*?)</script>', document, re.S)
    if not match:
        raise ValueError('viewer payload missing')
    payload = json.loads(match.group(1))
    assert len(payload['metric_order']) == 37
    tiles = []
    for p in payload['products']:
        tile = p['tile_id']
        cloud = root/'cloud'/tile
        terrain = root/'terrain'/tile
        new = arrays(cloud/'summary.npz')
        old = arrays(previous_cloud/tile/'summary.npz')
        assert set(new) == set(old) and len(new) == 21
        unchanged = sorted(set(new)-set(CORRECTED))
        assert all(np.array_equal(new[k], old[k], equal_nan=True) for k in unchanged)
        new_terrain, old_terrain = arrays(terrain/'terrain.npz'), arrays(previous_terrain/tile/'terrain.npz')
        assert set(new_terrain) == set(old_terrain) and len(new_terrain) == 16
        assert all(np.array_equal(new_terrain[k], old_terrain[k], equal_nan=True) for k in new_terrain)
        terrain_report = read(terrain/'terrain_report.json')
        old_report = read(previous_terrain/tile/'terrain_report.json')
        for key in ['terrain_analysis_pixels', 'terrain_analysis_area_km2', 'retained_mountain_area_share']:
            assert terrain_report['domain'][key] == old_report['domain'][key]
        assert (terrain_report['matched_comparison']['metrics']['annual_model_cloud_fraction'] ==
                old_report['matched_comparison']['metrics']['annual_model_cloud_fraction'])

        rasters, points_count = [], 0
        for directory in (cloud, terrain/'rasters'):
            manifest = read(directory/'manifest.json')
            values = arrays(directory/'summary.npz')
            grid = manifest['grid']
            for definition in manifest['indicators']:
                key = definition['id']
                asset = manifest['assets']['rasters'][key]
                path = directory/asset['href']
                with rasterio.open(path) as ds:
                    assert ds.count == 1 and ds.dtypes == ('float32',)
                    assert ds.crs.to_epsg() == 4326 and tuple(ds.transform)[:6] == tuple(grid['transform'])
                    assert ds.shape == tuple(grid['shape']) and ds.units == (definition['unit'],)
                    assert ds.tags(ns='IMAGE_STRUCTURE')['LAYOUT'] == 'COG'
                    assert np.array_equal(ds.read(1), values[key].astype('float32'), equal_nan=True)
                    assert ds.tags()['quantity_kind'] == manifest['metadata']['quantity_kind']
                    if directory == cloud:
                        assert json.loads(ds.tags()['diel_aggregation']) == manifest['metadata']['diel_aggregation']
                rasters.append({'id': key, 'path': str(path.relative_to(root)),
                                'sha256': sha256(path), 'status': 'passed'})
            for point in read(directory/'points.json')['points']:
                r, c = point['row'], point['col']
                for key, v in point['values'].items():
                    expected = values[key][r, c]
                    assert v == float(expected) if np.isfinite(expected) else v is None
                points_count += 1

        support = arrays(cloud/'diel_reaggregation_support.npz')
        rr, cc = support['row'], support['col']
        recombined = (new[CORRECTED[0]][rr, cc]*support['annual_day_sample_share'] +
                      new[CORRECTED[1]][rr, cc]*support['annual_night_sample_share'])
        internal_error = float(np.max(np.abs(recombined-support['reconstructed_annual_model_cloud_fraction'])))
        pooled_error = float(np.max(np.abs(recombined-new['annual_model_cloud_fraction'][rr, cc])))
        assert internal_error < 1e-12 and pooled_error < 1e-6
        assert np.allclose(support['annual_day_sample_share']+support['annual_night_sample_share'], 1, atol=1e-12, rtol=0)
        vr, vc = np.asarray(p['row']), np.asarray(p['col'])
        all_values = {**new, **new_terrain}
        for key in payload['metric_order']:
            actual = np.array([np.nan if v is None else v for v in p['values'][key]], float)
            assert np.array_equal(actual, all_values[key][vr, vc], equal_nan=True), (tile, key)
        assert p['source_manifest_sha256'] == sha256(cloud/'manifest.json')
        assert p['source_npz_sha256'] == sha256(cloud/'summary.npz')
        assert p['metadata']['diel_aggregation'] == read(cloud/'manifest.json')['metadata']['diel_aggregation']
        for key in new_terrain:
            assert p['definitions'][key]['quantity_kind'] == 'terrain_diagnostic'
            assert p['definitions'][key]['input_time_support'] == 'static_terrain'
        audit = read(cloud/'diel_reaggregation_audit.json')
        tiles.append({'tile': tile, 'status': 'passed', 'cogs': len(rasters), 'rasters': rasters,
                      'unchanged_cloud_indicators': unchanged,
                      'all_16_terrain_arrays_unchanged': True,
                      'annual_terrain_comparison_unchanged': True,
                      'point_records_checked': points_count,
                      'viewer_source_pixels_checked': len(vr), 'viewer_indicators_checked': 37,
                      'internal_recombination_max_error': internal_error,
                      'source_annual_recombination_max_error': pooled_error,
                      'diel_reaggregation': audit})
    result = {'schema_version': 'kiri.mountain_viewer_v2_data_verification.v1',
              'status': 'passed', 'source_period': payload['source_period'],
              'viewer_sha256': sha256(root/'viewer.html'),
              'viewer_size_bytes': (root/'viewer.html').stat().st_size,
              'metric_count': 37, 'metric_groups': payload['metric_groups'],
              'total_cogs': sum(x['cogs'] for x in tiles), 'tiles': tiles,
              'scope': 'Source identity, exact retained values, COG export and aggregation arithmetic; not empirical mountain fog calibration.'}
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False)+'\n')
    print(json.dumps({'output': str(output), 'status': result['status'], 'cogs': result['total_cogs'],
                      'viewer_sha256': result['viewer_sha256']}))
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', required=True)
    parser.add_argument('--previous-cloud', required=True)
    parser.add_argument('--previous-terrain', required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    verify(args.root, args.previous_cloud, args.previous_terrain, args.output)
