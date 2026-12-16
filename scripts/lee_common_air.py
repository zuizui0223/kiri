"""Kiri terrain counterfactual. Same dry starting air at every upwind origin.

Outputs are synthetic forcing contrasts on observed terrain. They are not annual
or observed cloud frequencies. Run from the repository root using lee_cross/terrain.
"""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import argparse
import csv
import numpy as np
from scripts.lee_terrain import targets
from scipy.ndimage import map_coordinates
from scripts.lee_model import integrate, kernel

TILES = ('N30E130', 'N38E138')
BEARINGS = np.arange(16) * 22.5   # clockwise, radians converted below
LCLS = (100, 300, 500)
T0, P0, WIND = 294.15, 95000., 10.
OUTPUT = Path('lee_cross')


def humidity(height):
    """Invert the same e(T)=es(T) used in the parcel kernel at height m AGL rise."""
    td = T0 - 9.80665 / 1004 * height
    pressure = P0 * (td / T0) ** (1004 / 287.05)
    es = 611.2 * np.exp(17.67 * (td - 273.15) / (td - 29.65))
    return .622 * es / (pressure - (1 - .622) * es)


def paths(site, bearing):
    """Source first. Reject missing or out-of-bounds heights at any path node."""
    theta = np.radians(bearing)
    d = np.arange(5000, -1, -100)
    rr = site['r'][:, None] - d * (np.cos(theta) / site['dy'])
    cc = site['c'][:, None] + d * (np.sin(theta) / site['dx'])[:, None]
    z = map_coordinates(site['grid'], [rr, cc], order=1, mode='constant', cval=np.nan)
    if not np.isfinite(z).all():
        raise ValueError('Upwind 5 km outside valid DSM, aborting paired comparison')
    np.testing.assert_allclose(z[:, -1], site['h'], atol=.0001, rtol=0)
    z[:, -1] = site['h']
    return z


def run_side(site, bearing, keyset):
    z = paths(site, bearing)
    k = np.searchsorted(keyset, site['key'])
    np.testing.assert_array_equal(keyset[k], site['key'])
    def mass(mask):
        return np.bincount(k, weights=site['w'] * mask, minlength=len(keyset))
    records = []
    for lev in LCLS:
        inp = [np.full(len(z), v, float) for v in (T0, P0, humidity(lev), WIND, lev)]
        parcel = integrate(z, *inp)
        np.testing.assert_allclose(parcel['D_exact'], lev, atol=1e-6, rtol=0)
        assert np.all(parcel['min_dry_K'] > 273.15)
        net = parcel['net_exact']
        end = net & (parcel['end_gkg'] >= .01)
        repeat = net & (parcel['episodes'] >= 2)
        ref = end & (parcel['maxgap_m'] >= 100. - 1e-7)
        assert not (ref & ~repeat).any()
        records.append(np.stack([mass(v) for v in (net, end, repeat, ref)]))
    return np.stack(records)


def dump(name, rows):
    with (OUTPUT / ('common_' + name + '.csv')).open('w', newline='') as f:
        out = csv.DictWriter(f, fieldnames=rows[0].keys(), lineterminator='\n')
        out.writeheader()
        out.writerows(rows)


def evaluate(results, weights, area):
    """Sum area-weighted matched cells and standardized conditional rates."""
    # results is shape 2 regions x conditions x metrics x strata
    rates = results / area[:, None, None, :]
    pooled = (rates * weights).sum(-1).mean(axis=1)
    net, arrival, repeat, ref = pooled.T
    # Common mass from *each forcing and terrain stratum*, not post hoc pairing.
    den = rates[:, :, 1, :]
    num = rates[:, :, 3, :]
    shared = den.min(axis=0) * weights
    assert shared.sum() > 0 and np.all(net > 0) and np.all(arrival > 0)
    direct = (np.divide(num, den, out=np.zeros_like(num), where=den>0)*shared).sum((1,2))/shared.sum()
    pub = dict(n_conditions=results.shape[1], shared_mass_pct=100*shared.sum()/results.shape[1])
    for label, a in [('end', arrival), ('reformed_all', ref), ('repeat_net', repeat/net),
                     ('reformed_end', ref/arrival), ('reformed_shared_end', direct)]:
        pub['yaku_' + label + '_pct'] = a[0]*100
        pub['sado_' + label + '_pct'] = a[1]*100
        pub['delta_' + label + '_pp'] = (a[1]-a[0])*100
    return {k:(round(float(v), 6) if k!='n_conditions' else v) for k,v in pub.items()}


def execute(workers):
    OUTPUT.mkdir(parents=True,exist_ok=True)
    sites = [targets(tile) for tile in TILES]
    keyset = np.union1d(*[np.unique(s['key']) for s in sites])
    bins = [np.searchsorted(keyset, s['key']) for s in sites]
    counts = np.stack([np.bincount(idx, minlength=len(keyset)) for idx in bins])
    area = np.stack([np.bincount(idx, weights=s['w'], minlength=len(keyset))
                     for idx, s in zip(bins,sites)])
    kernel()
    def task(az):
        side = np.stack([run_side(s, az, keyset) for s in sites])
        print(az, 'done', flush=True)
        return side
    with ThreadPoolExecutor(max_workers=workers) as pool:
        results = np.stack(list(pool.map(task, BEARINGS)), axis=1)
    forcing_rows, bearing_rows, summary = [], [], []
    for minimum in [5, 1, 20]:
        eligible = (counts >= minimum).all(axis=0)
        w = (area / area.sum(1, keepdims=True)).min(0)[eligible]
        w /= w.sum()
        a = area[:, eligible]
        X = results[..., eligible]
        def measure(values):
            return evaluate(values.reshape(2, -1, 4, len(w)), w, a)
        hdr = dict(min_pixels=minimum, common_strata=eligible.sum(),
                   yaku_pixels=counts[0, eligible].sum(), sado_pixels=counts[1, eligible].sum())
        summary.append(dict(**hdr, lcl_m='all', **measure(X)))
        for j, lev in enumerate(LCLS):
            summary.append(dict(**hdr, lcl_m=lev, **measure(X[:, :, j])))
        if minimum != 5:
            continue
        for i, az in enumerate(BEARINGS):
            bearing_rows.append(dict(upwind_deg=az, **measure(X[:, i])))
            for j, lev in enumerate(LCLS):
                forcing_rows.append(dict(upwind_deg=az, lcl_m=lev, source_q_kgkg=humidity(lev),
                                         **measure(X[:, i, j])))
    dump('summary', summary)
    dump('bearing', bearing_rows)
    dump('forcing', forcing_rows)
    print(summary[0])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers', type=int, default=2)
    execute(parser.parse_args().workers)
