"""Fog sequences on the full hourly grid. Unknown slots never bridge a run."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd


def metrics(y, minutes, month, tolerance=30):
    known = np.isfinite(y)
    fog = y == 1
    valid = known[:-1] & known[1:] & (np.abs(np.diff(minutes)-60) <= tolerance)
    origin = valid & fog[:-1]
    repeat = origin & fog[1:]
    start = valid & ~fog[:-1] & fog[1:]
    n = int(origin.sum())
    # Expected repeats under independent within-month, within-UTC-hour permutations.
    group = month*24 + np.arange(len(y)) % 24
    totals = np.bincount(group[known], minlength=312)
    p = np.bincount(group[fog], minlength=312)/np.maximum(totals, 1)
    expected = (p[group[:-1]]*p[group[1:]])[valid].sum()
    first = np.flatnonzero(fog & ~np.r_[False, repeat])
    last = np.flatnonzero(fog & ~np.r_[repeat, False])
    complete = np.r_[False, start][first] & np.r_[origin & ~fog[1:], False][last]
    count = last-first+1
    assert count.sum() == fog.sum()
    out = dict(known=int(known.sum()), fog=int(fog.sum()),
               share=fog.mean()/known.mean() if known.any() else np.nan,
               pairs=int(valid.sum()), fog_origins=n, repeats=int(repeat.sum()),
               persistence=repeat.sum()/n if n else np.nan,
               expected_pairs=expected, starts=int(start.sum()), clear_origins=int(valid.sum()-n),
               runs=len(count), bounded=int(complete.sum()),
               bounded_single=int((count[complete]==1).sum()),
               bounded_median_slots=np.median(count[complete]) if complete.any() else np.nan)
    for k in [3,6]:
        full = np.lib.stride_tricks.sliding_window_view(valid,k-1).all(axis=1)
        exposed = full & fog[:len(full)]
        positive = exposed & np.lib.stride_tricks.sliding_window_view(fog,k).all(axis=1)
        out[f'eligible{k}'] = int(exposed.sum())
        out[f'all{k}'] = int(positive.sum())
    return out


def calculate(root):
    rows = []
    for year in (2021,2023):
        slots = pd.date_range(str(year), periods=8760, freq='h', tz='UTC')
        files = sorted((root/'reports'/str(year)).glob('*.csv.gz'))
        assert len(files)==180
        for path in files:
            d = pd.read_csv(path, usecols=['slot','time','fog','weather_code_available'])
            assert np.array_equal(d.slot,slots.astype(str))
            y = d.fog.to_numpy(float)
            assert np.isin(y[np.isfinite(y)],[0,1]).all()
            m = ((pd.to_datetime(d.time,utc=True)-slots[0]).dt.total_seconds()/60).to_numpy()
            for kind in ['main','tight','coded']:
                values = np.where(d.weather_code_available==1,y,np.nan) if kind=='coded' else y
                rows.append(dict(year=year, station=path.name.split('_')[0], kind=kind,
                                 **metrics(values,m,slots.month.to_numpy(),10 if kind=='tight' else 30)))
    return pd.DataFrame(rows)


if __name__=='__main__':
    data = calculate(Path(sys.argv[1]))
    dest = Path('lee_obs/duration')
    dest.mkdir(exist_ok=True)
    for kind, sample in data.groupby('kind'):
        sample.to_csv(dest/(kind+'.csv'),index=False,float_format='%.8f')
