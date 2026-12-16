"""Bounds on sequences of hourly station reports. Never interpolate a missing label."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd


def deficit(t, dew):
    def es(c):
        return .6108*np.exp(17.27*c/(c+237.3))
    return np.maximum(0,es(t-273.15)-es(dew-273.15))


def streak(mask):
    i = np.arange(len(mask))
    return i-np.maximum.accumulate(np.where(mask,-1,i))


def measure(y, v, minutes):
    low, high = streak(y==0), streak(y!=1)
    out = dict(max_lo=low.max(), max_hi=high.max())
    exits = (y[:-1]==1)&(y[1:]==0)&(np.abs(np.diff(minutes)-60)<=30)
    out['exits'] = exits.sum()
    # Count fully observed, fog-bounded gaps only if every link is 30-90 min.
    linked = np.abs(np.diff(minutes)-60)<=30
    start = np.flatnonzero(exits)+1
    length = streak((y==0)[::-1])[::-1][start]
    end = start+length
    bad = np.r_[0,np.cumsum(~linked)]
    inside = end<len(y)
    last = end[inside]
    good = (y[last]==1)&(bad[last]==bad[start[inside]-1])
    bounded = length[inside][good]
    out['bounded'] = len(bounded)
    out['median_bounded'] = np.median(bounded) if len(bounded) else np.nan
    out['v_known'] = np.isfinite(v).sum()
    for k in [24,72,168]:
        out[f'w{k}_lo'] = (low>=k).sum()
        out[f'w{k}_hi'] = (high>=k).sum()
        # First nonfog report is the first slot in each post-exit window.
        starts = start[start+k<=len(y)]
        out[f'exits{k}'] = len(starts)
        for label,seq in [('lo',low),('hi',high)]:
            out[f'after{k}_{label}'] = (seq[starts+k-1]>=k).sum()
    for threshold in [.5,1.,1.5]:
        key = 'v'+str(int(10*threshold))
        dry = v>=threshold
        possible = dry|~np.isfinite(v)
        out[key+'_lo'] = ((low>=72)&dry).sum()
        out[key+'_hi'] = ((high>=72)&possible).sum()
        out[key+'_run_lo'] = streak((y==0)&dry).max()
        out[key+'_run_hi'] = streak((y!=1)&possible).max()
    return out


def build(root):
    base = pd.read_csv('lee_obs/duration/main.csv',dtype={'station':str})
    quality = (base.known>=.9*8760)&(base.fog_origins>=20)&(base.fog_origins>=.9*base.fog)
    ids = set(base[quality].groupby('station').size().loc[lambda s:s==2].index)
    rows = []
    for r in base.itertuples():
        path = root/'reports'/str(r.year)/f'{r.station}_{r.year}.csv.gz'
        d = pd.read_csv(path, usecols=['slot','time','fog','t_K','td_K'])
        slots = pd.date_range(str(r.year),periods=8760,freq='h',tz='UTC')
        assert np.array_equal(pd.to_datetime(d.slot,utc=True),slots)
        minutes = ((pd.to_datetime(d.time,utc=True)-slots[0]).dt.total_seconds()/60).to_numpy()
        y = d.fog.to_numpy(float)
        assert np.isfinite(y).sum()==r.known and (y==1).sum()==r.fog
        v = deficit(d.t_K.to_numpy(float),d.td_K.to_numpy(float))
        rows.append(dict(station=r.station,year=r.year,common=int(r.station in ids),
                         known=r.known,fog=r.fog,**measure(y,v,minutes)))
    return pd.DataFrame(rows)


if __name__=='__main__':
    data = build(Path(sys.argv[1]))
    dest = Path('lee_obs/gaps')
    dest.mkdir(exist_ok=True)
    for year, part in data.groupby('year'):
        part.to_csv(dest/f'{year}.csv',index=False)
    data[data.common==1].to_csv(dest/'common.csv',index=False)
