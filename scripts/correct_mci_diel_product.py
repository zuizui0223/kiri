"""Reaggregate annual sampled day/night diagnostics from archived MCI moments."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from kiri.mci_diel_products import CORRECTED, METHOD, NativeDielMoments, sha256, update_manifest
from kiri.product_export import export_product, validate_grid


def run(product, acc, output, *, cog=False):
    source, output = Path(product), Path(output)
    if output.exists():
        raise FileExistsError('output already exists: ' + str(output))
    manifest = json.loads((source/'manifest.json').read_text())
    meta = manifest['metadata']
    if (meta.get('quantity_kind') != 'model_cloud_fraction_diagnostic' or meta.get('height_m') != 0
            or meta.get('terrain_kind') != 'dsm' or meta.get('diel_aggregation')):
        raise ValueError('expected an original DSM+0 sampled cloud product')
    grid = validate_grid(manifest['grid'])
    a, b, x0, d, e, y0 = grid['transform']
    if b or d or a <= 0 or e >= 0:
        raise ValueError('requires north-up geographic product')
    period = meta['source_period']
    moments, audit = NativeDielMoments.from_archive(acc, period['start_year'], period['end_year'])
    old_sources = {(s['month'], s['role']): s['sha256'] for s in manifest['sampling_audit']['source_files']}
    new_sources = {(s['month'], s['role']): s['sha256'] for s in audit['source_files']}
    if old_sources != new_sources:
        raise ValueError('monthly archives differ from the original product sampling audit')
    with np.load(source/'summary.npz', allow_pickle=False) as z:
        layers = {k: z[k].copy() for k in z.files}
    expected_ids = {item['id'] for item in manifest['indicators']}
    if set(layers) != expected_ids or any(x.shape != tuple(grid['shape']) for x in layers.values()):
        raise ValueError('source product arrays and manifest disagree')
    rows, cols = np.where(np.isfinite(layers['dsm_height_m']))
    if len(rows) == 0:
        raise ValueError('empty source DSM')
    lon, lat = x0+a*(cols+.5), y0+e*(rows+.5)
    q = moments.query(lon, lat, layers['dsm_height_m'][rows, cols])
    old_all = layers['annual_model_cloud_fraction'][rows, cols]
    finite = q['complete_support'] & np.isfinite(old_all) & np.isfinite(q['pooled_all'])
    if not finite.all():
        raise ValueError('this update requires complete native support for every finite DSM source pixel')
    pooled_error = float(np.max(np.abs(old_all-q['pooled_all'])))
    if pooled_error > 1e-6:
        raise ValueError('archived moments do not reproduce the original annual cloud field')
    new_values = [q['means'][0], q['means'][1], q['means'][1]-q['means'][0]]
    old_values = [layers[key][rows, cols].copy() for key in CORRECTED]
    for key, values in zip(CORRECTED, new_values):
        layers[key] = np.full(tuple(grid['shape']), np.nan)
        layers[key][rows, cols] = values
    radius = 6371000.
    area = radius**2*np.deg2rad(abs(a))*np.abs(np.sin(np.deg2rad(lat+abs(e)/2))-np.sin(np.deg2rad(lat-abs(e)/2)))
    mountain = layers['mountain_class'][rows, cols] > 0
    domains = {'finite_dsm': np.ones(len(rows), bool), 'mountain': mountain}
    comparison = []
    upstream_values = [q['interpolate_condition_then_pool'][0], q['interpolate_condition_then_pool'][1],
                       q['interpolate_condition_then_pool'][1]-q['interpolate_condition_then_pool'][0]]
    for name, mask in domains.items():
        for key, old, new, upstream in zip(CORRECTED, old_values, new_values, upstream_values):
            supported = mask & np.isfinite(old) & np.isfinite(new) & np.isfinite(upstream)
            weights = area[supported]
            comparison.append({'domain': name, 'indicator': key, 'pixels': int(supported.sum()),
                'old_mean': float(np.average(old[supported], weights=weights)),
                'corrected_mean': float(np.average(new[supported], weights=weights)),
                'interpolate_condition_then_pool_mean': float(np.average(upstream[supported], weights=weights)),
                'maximum_change_from_old': float(np.max(np.abs(new[supported]-old[supported]))),
                'maximum_change_from_interpolate_condition_then_pool': float(np.max(np.abs(new[supported]-upstream[supported])))})
    input_hashes = {'manifest_sha256': sha256(source/'manifest.json'), 'npz_sha256': sha256(source/'summary.npz'),
                    'monthly_accumulators': {str(x['month']): x['sha256'] for x in audit['source_files'] if x['role'] == 'accumulator'}}
    product_manifest = update_manifest(manifest, input_hashes, audit)
    points_doc = json.loads((source/'points.json').read_text())
    points = [(p['row'], p['col']) for p in points_doc.get('points', [])]
    result = export_product({'layers': layers, 'manifest': product_manifest}, grid, output, points=points, cog=cog)
    # No source or earlier deliverable is modified.
    if sha256(source/'manifest.json') != input_hashes['manifest_sha256'] or sha256(source/'summary.npz') != input_hashes['npz_sha256']:
        raise ValueError('source product changed during reaggregation')
    receipt = {'schema_version': 'kiri.mci_diel_reaggregation.v1', 'status': 'passed', 'method': METHOD,
        'tile': meta.get('provenance', {}).get('tile_id', source.name), 'source_period': period,
        'native_column_count': len(moments.ids), 'finite_dsm_pixels': len(rows),
        'complete_positive_corner_support_pixels': int(q['complete_support'].sum()),
        'maximum_all_sample_replay_error': pooled_error,
        'maximum_internal_recombination_error': float(np.max(np.abs(np.sum(q['means']*q['shares'], axis=0)-q['pooled_all']))),
        'source_files': input_hashes, 'comparison': comparison,
        'new_manifest_sha256': sha256(output/'manifest.json'), 'new_npz_sha256': sha256(output/'summary.npz'),
        'unchanged_indicator_ids': sorted(set(layers)-set(CORRECTED)),
        'interpretation': product_manifest['metadata']['diel_aggregation']}
    (output/'diel_reaggregation_audit.json').write_text(json.dumps(receipt, ensure_ascii=False, indent=2, allow_nan=False)+'\n')
    np.savez_compressed(output/'diel_reaggregation_support.npz', row=rows, col=cols,
                        annual_day_sample_share=q['shares'][0], annual_night_sample_share=q['shares'][1],
                        reconstructed_annual_model_cloud_fraction=q['pooled_all'])
    return {**result, 'diel_reaggregation': receipt}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--product', required=True)
    parser.add_argument('--acc', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--cog', action='store_true')
    args = parser.parse_args()
    print(json.dumps(run(args.product, args.acc, args.output, cog=args.cog), indent=2))
