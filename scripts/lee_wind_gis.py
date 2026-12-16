"""Export the 48 categorical upwind scenarios to one checked COG per tile."""
import csv
from pathlib import Path
from shutil import copyfile

import numpy as np
import rasterio as rio
from rasterio.transform import Affine

from scripts.lee_terrain import targets, TILES
from scripts.lee_wind import BEARINGS, LCLS, WIND_DIR, validate

DEST = Path('dist/wind_gis')
SCENARIOS = [(b, h) for b in BEARINGS for h in LCLS]
NODATA = 255


def load(tile, site):
    with np.load(WIND_DIR / f'{tile}.npz') as f:
        for key, expected in [('row', site['row']), ('col', site['col']),
                              ('transform', site['tr']), ('bearing', BEARINGS),
                              ('lcl_m', LCLS)]:
            np.testing.assert_array_equal(f[key], expected)
        state = f['state']
    if (state.shape != (16, 3, len(site['h'])) or state.dtype != np.uint8
            or state.max() > 2):
        raise ValueError(f'Invalid wind cube for {tile}')
    return state


def export(tile, site, state):
    rows, cols = site['row'], site['col']
    r, c = rows - rows.min(), cols - cols.min()
    tr = Affine.from_gdal(*site['tr']) * Affine.translation(int(cols.min()), int(rows.min()))
    grid = np.full((48, r.max()+1, c.max()+1), NODATA, dtype=np.uint8)
    source = state.reshape(48, -1)
    grid[:, r, c] = source
    np.testing.assert_equal(np.count_nonzero(grid[0] != NODATA), len(r))
    name = f'Kiri_Wind_{tile}.tif'
    path = DEST / name
    desc = tuple(f'upwind_{b:05.1f}deg_lcl_{h}m' for b, h in SCENARIOS)
    with rio.open(path, 'w', driver='COG', width=grid.shape[2], height=grid.shape[1],
                  count=48, dtype='uint8', crs='EPSG:4326', transform=tr, nodata=NODATA,
                  compress='DEFLATE', blocksize=256, resampling='NEAREST') as ds:
        ds.write(grid)
        ds.descriptions = desc
        ds.update_tags(tile=tile, states='0=endpoint fails, 1=endpoint only, 2=reformation',
                       forcing='model scenarios; 5 km upwind; 100 m AGL; 10 m/s; 294.15 K; 950 hPa')
    with rio.open(path) as ds:
        np.testing.assert_equal(ds.tags(ns='IMAGE_STRUCTURE')['LAYOUT'], 'COG')
        np.testing.assert_equal(ds.crs.to_epsg(), 4326)
        np.testing.assert_equal(ds.descriptions, desc)
        np.testing.assert_equal(ds.nodata, NODATA)
        np.testing.assert_allclose(ds.transform, tr, rtol=0, atol=1e-12)
        x, y = ds.transform * (c + .5, r + .5)
        np.testing.assert_allclose([x, y], [site['lon'], site['lat']], rtol=0, atol=1e-10)
        check = ds.read()
        np.testing.assert_array_equal(check, grid)
        np.testing.assert_array_equal(check[:, r, c], source)
        print(name, ds.width, ds.height, ds.count, 'verified', flush=True)
    w = site['w']
    for band, ((b, h), values) in enumerate(zip(SCENARIOS, source), 1):
        end = values > 0
        ref = values == 2
        we, wr = w[end].sum(), w[ref].sum()
        yield dict(file=name, tile=tile, band=band, upwind_deg=b, lcl_m=h,
                   target_pixels=len(w), end_pixels=int(end.sum()), ref_pixels=int(ref.sum()),
                   end_area_pct=round(100*we/w.sum(), 6),
                   ref_area_pct=round(100*wr/w.sum(), 6),
                   ref_within_end_area_pct=round(100*wr/we, 6) if we else '')


def paired(tile, cube):
    """Raw pixel counts. Exclude directions failing the endpoint test."""
    def percent(k, n):
        return round(100 * int(k) / int(n), 6) if n else ''

    bearings = list(BEARINGS)
    for i, h in enumerate(LCLS):
        data = cube[:, i]
        sw, nw = data[bearings.index(225)], data[bearings.index(315)]
        joint = ((sw > 0) & (nw > 0)).sum()
        sw_only = ((sw == 2) & (nw == 1)).sum()
        nw_only = ((sw == 1) & (nw == 2)).sum()
        both = ((sw == 2) & (nw == 2)).sum()
        neither = ((sw == 1) & (nw == 1)).sum()
        switch = sw_only + nw_only
        np.testing.assert_equal(joint, switch + both + neither)
        support = (data > 0).sum(axis=0) >= 4
        mixed = (support & (data == 1).any(axis=0) & (data == 2).any(axis=0)).sum()
        yield dict(tile=tile, lcl_m=h, target_pixels=len(sw), sw_nw_end_pixels=joint,
                   sw_only_ref=sw_only, nw_only_ref=nw_only, both_ref=both, neither_ref=neither,
                   pair_switch_pixels=switch, pair_switch_pct=percent(switch, joint),
                   end_ge4_pixels=support.sum(), mixed_ge4_pixels=mixed,
                   mixed_ge4_pct=percent(mixed, support.sum()))


def write(name, rows):
    with (DEST / name).open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys(), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def main():
    sites = [targets(tile) for tile in TILES]
    cubes = [load(tile, s) for tile, s in zip(TILES, sites)]
    validate(cubes, sites)
    DEST.mkdir(parents=True, exist_ok=True)
    write('index.csv', [r for t, s, a in zip(TILES, sites, cubes) for r in export(t, s, a)])
    write('paired.csv', [r for t, a in zip(TILES, cubes) for r in paired(t, a)])
    copyfile('lee_cross/WIND_GIS.md', DEST / 'WIND_GIS.md')


if __name__ == '__main__':
    main()
