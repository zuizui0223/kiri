"""Windward terrain gain at high stations in 2023. Rotate whole station histories."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd

YEAR = 2023
SECTORS = 16
MIN_DATES = 5
DRAWS = 19999
SEED = 34007
DISTANCES = (5000, 1000)
SPEC = ('weather', 'calendar')
VALUES = ('fog', 'wind_ms', 'wind_deg', 't_K', 'td_K')


def sector(degrees):
    return np.floor((np.asarray(degrees, float) + 11.25) / 22.5).astype(int) % SECTORS


def usable(frame):
    a = frame.loc[:, list(VALUES)].to_numpy(float)
    ok = (np.isfinite(a).all(axis=1) & np.isin(a[:, 0], [0, 1]) &
          (a[:, 1] >= 1) & (a[:, 2] >= 0) & (a[:, 2] < 360))
    return frame.loc[ok].copy()


def strata(frame, spec):
    # All ISD temperatures and speeds are in tenths. Restore integers before binning.
    clock = frame.slot.dt
    bins = [clock.month.to_numpy(), clock.hour.to_numpy() // 3]
    if spec == 'weather':
        temp = np.rint((frame.t_K.to_numpy()-273.15)*10).astype(int)
        dew = np.rint((frame.td_K.to_numpy()-273.15)*10).astype(int)
        wind = np.rint(frame.wind_ms.to_numpy()*10).astype(int)
        bins += [temp//50, np.maximum(temp-dew, 0)//10, (wind-10)//20]
    elif spec != 'calendar':
        raise ValueError(spec)
    return np.unique(np.column_stack(bins), axis=0, return_inverse=True)[1].reshape(-1)


def contrast(frame, spec):
    """The 16 signed sector weights give the contrasts for any terrain vector."""
    y = frame.fog.to_numpy(float)
    k = strata(frame, spec)
    n = np.bincount(k)
    pos = np.bincount(k, weights=y)
    neg = n-pos
    mixed = (pos>0)&(neg>0)
    match = mixed[k]
    dates = frame.slot.dt.dayofyear.to_numpy()
    info = dict(matched_strata=int(mixed.sum()))
    for label, status in [('fog', 1), ('clear', 0)]:
        m = (y==status)&match
        info[label+'_rows'] = int(m.sum())
        info[label+'_dates'] = len(np.unique(dates[m]))
    info['supported'] = min(info['fog_dates'], info['clear_dates']) >= MIN_DATES
    mass = np.sum(pos*neg/n)
    info['mass'] = float(mass)
    if not mass:
        return info, None
    # Weighted mean of within-bin differences, with n1*n0/(n1+n0) weights.
    signed = (y-pos[k]/n[k])/mass
    np.testing.assert_allclose([signed[y==1].sum(),signed[y==0].sum()], [1,-1], atol=1e-10)
    vec = np.bincount(sector(frame.wind_deg), weights=signed, minlength=SECTORS)
    return info, vec


def rotations(vec, gain):
    ix = (np.arange(SECTORS)[:, None] + np.arange(SECTORS)) % SECTORS
    out = gain[ix] @ vec
    np.testing.assert_allclose(out.mean(), 0, atol=1e-8)
    return out


def summarize(scores, seed):
    out = dict(stations=len(scores))
    if not len(scores):
        return out
    a = np.asarray(scores)
    obs = a[:, 0]
    n = len(obs)
    rng = np.random.default_rng(seed)
    # Same offset for every hour at a given station. Never shuffle individual labels.
    offsets = rng.integers(SECTORS, size=(DRAWS, n))
    null = a[np.arange(n), offsets].mean(axis=1)
    q = np.quantile(null, [.025,.975])
    out.update(positive_sites=int((obs>1e-8).sum()), zero_sites=int((abs(obs)<=1e-8).sum()),
               mean_m=obs.mean(), median_m=np.median(obs),
               q25_m=np.quantile(obs,.25), q75_m=np.quantile(obs,.75),
               opposite_m=a[:,8].mean(), null_mean_m=null.mean(),
               null_lo_m=q[0], null_hi_m=q[1],
               upper_tail=(1+np.count_nonzero(null>=obs.mean()-1e-10))/(DRAWS+1),
               draws=DRAWS, seed=seed)
    if n>1:
        boot = obs[rng.integers(n,size=(DRAWS,n))].mean(axis=1)
        lo,hi = np.quantile(boot,[.025,.975])
        loo = (obs.sum()-obs)/(n-1)
        out.update(boot_lo_m=lo,boot_hi_m=hi,loo_min_m=loo.min(),loo_max_m=loo.max())
    return out


def compute(root, dest,year=2023):
    plan = pd.read_csv(dest/'plan_2023.csv', dtype={'station': str})
    assert len(plan)==180 and plan.station.is_unique and plan.year.eq(YEAR).all()
    assert year in [2023,2021]
    if year==2021:
        dest=dest/'repeat2021'
        dest.mkdir(exist_ok=True)
    overview, results = [], []
    clock = pd.date_range(f'{year}-01-01', periods=8760, freq='h', tz='UTC')
    for site in plan.itertuples(index=False):
        sid = site.station
        with np.load(root/'terrain'/'2023'/f'{sid}.npz') as t:
            assert str(t['station'])==sid
            np.testing.assert_allclose([t['lat'],t['lon'],t['elevation_m']],
                                       [site.lat,site.lon,site.elevation_m],atol=1e-7,rtol=0)
            support = bool(t['complete'] and t['center_ok'])
            z = t['z']
            np.testing.assert_allclose(t['bearing'],np.arange(16)*22.5)
            np.testing.assert_allclose(t['distance_m'],np.arange(5000,-1,-100))
            relief = float(t['relief_m'])
        row = dict(station=sid,relief_m=relief,terrain_ok=support)
        overview.append(row)
        assert z.shape==(16,51)
        path = root/'reports'/str(year)/f'{sid}_{year}.csv.gz'
        frame = pd.read_csv(path,usecols=['station','slot','unknown_reason',*VALUES],dtype={'station':str})
        frame['slot'] = pd.to_datetime(frame.slot,utc=True)
        assert frame.station.eq(sid).all() and np.array_equal(frame.slot,clock)
        row.update(fetch_or_decode_failed=bool(frame.unknown_reason.eq('fetch_or_decode_failed').all()),
                   label_count=int(frame.fog.notna().sum()))
        if not support:
            continue
        assert np.isfinite(z).all()
        np.testing.assert_allclose(z[:,-1],z[0,-1])
        d = usable(frame)
        row.update(eligible=len(d),positive=int(d.fog.sum()))
        for spec in SPEC:
            info,vec = contrast(d,spec)
            row.update({spec+'_'+k:v for k,v in info.items()})
            if not info['supported']:
                continue
            for dist in DISTANCES:
                gain = z[:,-1]-z[:,50-dist//100]
                score = rotations(vec,gain)
                rec = dict(station=sid,relief_m=relief,match=spec,distance_m=dist,**info)
                rec.update({f'offset_{j}_m':v for j,v in enumerate(score)})
                results.append(rec)
    summary=[]
    for i,spec in enumerate(SPEC):
        for j,distance in enumerate(DISTANCES):
            for k,relief in enumerate([0,300]):
                subset=[r for r in results if r['match']==spec and
                        r['distance_m']==distance and r['relief_m']>=relief]
                scores=[[r[f'offset_{b}_m'] for b in range(SECTORS)] for r in subset]
                values=summarize(scores,SEED+4*i+2*j+k)
                summary.append(dict(match=spec,distance_m=distance,relief_min_m=relief,
                                    fog_rows=sum(r['fog_rows'] for r in subset),
                                    clear_rows=sum(r['clear_rows'] for r in subset),**values))
    # Descriptive post-hoc check: compare calendar and weather on identical sites.
    # The individual hours still differ across the two matching specifications.
    shared=[]
    for distance in DISTANCES:
        core={r['station'] for r in results if r['match']=='weather' and
              r['distance_m']==distance}
        for spec in SPEC:
            pairs=[r for r in results if r['station'] in core and r['match']==spec and
                   r['distance_m']==distance]
            assert len(pairs)==len(core)
            values=np.array([r['offset_0_m'] for r in pairs])
            if len(values):
                shared.append(dict(match=spec,distance_m=distance,stations=len(pairs),
                                   fog_rows=sum(r['fog_rows'] for r in pairs),
                                   clear_rows=sum(r['clear_rows'] for r in pairs),
                                   mean_m=values.mean(),median_m=np.median(values),
                                   positive_sites=int((values>1e-8).sum())))
    for label,rows in [('support',overview),('sites',results),('summary',summary),
                       ('shared',shared)]:
        pd.DataFrame(rows).to_csv(dest/f'rotation_{label}.csv',index=False,float_format='%.8f')
    print(summary[0])


if __name__=='__main__':
    compute(Path(sys.argv[1]),Path(sys.argv[2]),int(sys.argv[3]) if len(sys.argv)>3 else 2023)
