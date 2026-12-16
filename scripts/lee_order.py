"""Reverse an equal-height subpath while preserving the rest of a 5 km profile.

From the repository root run python -m scripts.lee_order --workers 2
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv

import numpy as np
from scripts.lee_common_air import (TILES, BEARINGS, LCLS, T0, P0, WIND, OUTPUT,
                                    targets, paths, humidity, integrate, kernel)


def choose(z):
    """Longest span with endpoints within 1 m. Exclude exact ties and flat spans.

    Samples 0..5 and 45..50 are never modified. No atmospheric variable, signed
    height difference or liquid outcome is used to select the segment.
    """
    assert z.ndim == 2 and z.shape[1] == 51 and np.isfinite(z).all()
    first = np.zeros(len(z), int)
    last = first.copy()
    for d in range(38, 9, -1):
        idx = np.flatnonzero(last == 0)
        diff = np.abs(z[idx, 6:45-d] - z[idx, 6+d:45])
        delta = diff.min(1)
        k = 6 + diff.argmin(1)
        match = delta <= 1.
        unique = ((diff == delta[:, None]).sum(1) == 1)
        last[idx[match & ~unique]] = -1
        use = idx[match & unique]
        first[use] = k[match & unique]
        last[use] = first[use] + d
    rows = np.flatnonzero(last > 0)
    f, l = first[rows], last[rows]
    r = np.arange(len(rows))
    base = z[rows].copy()
    mean = (base[r, f] + base[r, l]) / 2
    base[r, f] = base[r, l] = mean
    j = np.arange(51)
    inside = (j >= f[:, None]) & (j <= l[:, None])
    perm = np.where(inside, (f+l)[:, None]-j, j)
    rev = np.take_along_axis(base, perm, axis=1)
    change = (base != rev).any(1)
    rows, base, rev = rows[change], base[change], rev[change]
    np.testing.assert_array_equal(np.sort(base), np.sort(rev))
    np.testing.assert_array_equal(np.sort(np.abs(np.diff(base))), np.sort(np.abs(np.diff(rev))))
    np.testing.assert_allclose(np.maximum(np.diff(base), 0).sum(1),
                               np.maximum(np.diff(rev), 0).sum(1), rtol=1e-12, atol=1e-9)
    assert np.all(np.abs(base-z[rows]) <= .500001)
    return rows, f[change], l[change], base, rev


def drop(z):
    """Largest earlier-to-later height loss anywhere along a path."""
    return (np.maximum.accumulate(z, axis=1)-z).max(1)


def simulate(z, lev, trace=False, dt=.25):
    args = [np.full(len(z), val, float) for val in (T0, P0, humidity(lev), WIND, lev)]
    out = integrate(z, *args, trace=trace, dt=dt)
    np.testing.assert_allclose(out['D_exact'], lev, rtol=0, atol=1e-6)
    assert np.all(out['min_dry_K'] > 273.15)
    out['end'] = out['net_exact'] & (out['end_gkg'] >= .01)
    return out


def effects(raw, a, b, delta, gap):
    """Pairwise event status for raw, snapped and reversed profiles."""
    def status(x):
        return x['end'] & (x['maxgap_m'] >= gap - 1.e-7)
    r, f, t = map(status, (raw, a, b))
    e, v = a['end'], b['end']
    both = e & v
    switched = both & (f != t)
    # The order of f and t is arbitrary when comparing the two drop magnitudes.
    greater = delta > 1.
    smaller = delta < -1.
    deeper = (f & greater) | (t & smaller)
    shallow = (t & greater) | (f & smaller)
    counts = dict(net_candidates=len(e), raw_end=raw['end'].sum(), orig_end=e.sum(),
                  rev_end=v.sum(), both_end=both.sum(), orig_all_ref=f.sum(),
                  rev_all_ref=t.sum(), all_switch=(f != t).sum(),
                  both_ref=(both & f & t).sum(), orig_only=(both & f & ~t).sum(),
                  rev_only=(both & ~f & t).sum(), both_switch=switched.sum(),
                  raw_snap_switch=(r != f).sum(), raw_snap_end=(raw['end'] != e).sum(),
                  drop_pairs=(both & (greater | smaller)).sum(),
                  deeper_only=(both & deeper & ~shallow).sum(),
                  shallower_only=(both & shallow & ~deeper).sum(),
                  both_repeat=(both & (a['episodes'] >= 2)).sum())
    assert counts['both_switch'] == counts['orig_only']+counts['rev_only']
    assert counts['both_switch'] <= counts['both_repeat']
    return counts, switched & (r == f) & deeper


def task(site, tile, az):
    z = paths(site, az)
    rows, f, l, base, rev = choose(z)
    dd = drop(base)-drop(rev)
    result, examples = [], []
    for lev in LCLS:
        # All three arms have the same net rise. Sub-threshold paths contribute
        # zero to unconditional event counts and are never conditionally eligible.
        k = np.flatnonzero(base[:, -1]-base[:, 0] >= lev - 1.e-6)
        original = z[rows[k]]
        raw, a, b = [simulate(p, lev) for p in (original, base[k], rev[k])]
        np.testing.assert_array_equal(a['episodes'], b['episodes'])
        np.testing.assert_array_equal(raw['net_exact'], b['net_exact'])
        for gap in (100, 500):
            counts, demo = effects(raw, a, b, dd[k], gap)
            result.append(dict(tile=tile, upwind_deg=az, lcl_m=lev, gap_m=gap,
                               total=len(z), selected=len(rows), **counts))
            if lev == 300 and gap == 100 and demo.any():
                i = k[np.flatnonzero(demo)[0]]
                arm = np.stack([z[rows[i]], base[i], rev[i]])
                out = simulate(arm, lev, trace=True)
                for j in range(51):
                    examples.append(dict(tile=tile, upwind_deg=az, lcl_m=lev,
                        row=int(site['row'][rows[i]]), col=int(site['col'][rows[i]]),
                        start_m=f[i]*100, stop_m=l[i]*100, x_m=j*100,
                        raw_m=arm[0,j], orig_m=arm[1,j], rev_m=arm[2,j],
                        saturation_m=arm[0,0]+lev, orig_gkg=out['series'][1,j],
                        rev_gkg=out['series'][2,j], orig_gap_m=out['maxgap_m'][1],
                        rev_gap_m=out['maxgap_m'][2]))
    print(tile, az, len(rows), flush=True)
    return result, examples


def summarize(rows, tile='all', lev='all', gap=100):
    subset = [v for v in rows if v['gap_m'] == gap and
              (tile == 'all' or v['tile'] == tile) and (lev == 'all' or v['lcl_m'] == lev)]
    counts = {k:sum(int(v[k]) for v in subset) for k in list(rows[0])[4:]}
    def pct(num, den):
        return round(100*num/den, 6) if den else ''
    d = counts
    return dict(tile=tile, lcl_m=lev, gap_m=gap, **counts,
        switch_both_pct=pct(d['both_switch'], d['both_end']),
        switch_repeat_pct=pct(d['both_switch'], d['both_repeat']),
        switch_all_pct=pct(d['all_switch'], d['selected']),
        raw_snap_all_pct=pct(d['raw_snap_switch'], d['selected']),
        orig_both_pct=pct(d['both_ref']+d['orig_only'], d['both_end']),
        rev_both_pct=pct(d['both_ref']+d['rev_only'], d['both_end']),
        deeper_wins_pct=pct(d['deeper_only'], d['deeper_only']+d['shallower_only']),
        deeper_delta_pp=pct(d['deeper_only']-d['shallower_only'], d['drop_pairs']))


def dump(name, rows):
    with (OUTPUT / ('order_' + name + '.csv')).open('w', newline='') as fp:
        writer = csv.DictWriter(fp, fieldnames=rows[0].keys(), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def execute(workers):
    kernel()
    sites = {tile:targets(tile) for tile in TILES}
    def run(arg):
        tile, bearing = arg
        return task(sites[tile], tile, bearing)
    rows, demos = [], []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for result, examples in pool.map(run, [(t, a) for t in TILES for a in BEARINGS]):
            rows.extend(result)
            demos.extend(examples)
    summary = [summarize(rows, tile, lev, gap) for gap in (100, 500)
               for tile in ('all', *TILES) for lev in ('all', *LCLS)]
    dump('forcing', rows)
    dump('summary', summary)
    if demos:
        dump('profiles', demos)
    print(summary[0])


def convergence():
    """Compare classifications at 0.25 s and 0.0625 s on a systematic subset."""
    checks = []
    for tile in TILES:
        site = targets(tile)
        for i, az in enumerate(BEARINGS):
            # Stagger the stride across bearings. Selection precedes any simulation.
            z = paths(site, az)[(17*i) % 64::64]
            _, _, _, base, rev = choose(z)
            for lev in LCLS:
                k = base[:, -1]-base[:, 0] >= lev - 1.e-6
                pair = np.concatenate([base[k], rev[k]])
                sim = [simulate(pair, lev, dt=step) for step in (.25, .0625)]
                for gap in (100, 500):
                    ends = [out['end'].reshape(2,-1) for out in sim]
                    joint = [e.all(0) for e in ends]
                    flags = [e & (out['maxgap_m'].reshape(2,-1) >= gap-1.e-7)
                             for e, out in zip(ends,sim)]
                    switches = [j & (f[0] != f[1]) for j, f in zip(joint,flags)]
                    checks.append(dict(tile=tile, upwind_deg=az, lcl_m=lev, gap_m=gap,
                        sampled=len(z), selected=len(base), joint=joint[0].sum(),
                        joint_fine=joint[1].sum(), end_changed=(ends[0] != ends[1]).sum(),
                        event_changed=(flags[0] != flags[1]).sum(), switches=switches[0].sum(),
                        switches_fine=switches[1].sum(),
                        switch_changed=(switches[0] != switches[1]).sum()))
    dump('timestep', checks)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers', type=int, default=2)
    parser.add_argument('--check', action='store_true', help='Run only the timestep check')
    args = parser.parse_args()
    if args.check:
        convergence()
    else:
        execute(args.workers)
