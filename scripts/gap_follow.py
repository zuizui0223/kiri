"""Exploratory follow-up of observed fog exits and matched clear controls."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from scripts.fog_gaps import deficit


def follow(d, horizon, adjust=True):
    v=deficit(d.t_K.to_numpy(),d.td_K.to_numpy())
    y=d.fog.to_numpy()
    t=pd.to_datetime(d.time,utc=True)
    slot=pd.to_datetime(d.slot,utc=True)
    valid=t.diff().dt.total_seconds().between(1800,5400).to_numpy()
    # Follow-up uses all weather, including returns of fog.
    future=np.lib.stride_tricks.sliding_window_view(v[1:],horizon).mean(axis=1)
    ii=np.arange(1,len(y)-horizon)
    complete=np.lib.stride_tricks.sliding_window_view(valid[1:],horizon).all(axis=1)
    ok=(y[ii]==0)&np.isfinite(y[ii-1])&valid[ii]&complete[ii]&np.isfinite(future[ii]+v[ii])
    i=ii[ok]
    a=pd.DataFrame(dict(month=slot.dt.month.to_numpy()[i],hour=slot.dt.hour.to_numpy()[i],
                        band=np.floor(v[i]*10),temp=np.floor((d.t_K.to_numpy()[i]-273.15)/5),
                        exit=y[i-1],initial=v[i],later=future[i]))
    keys=['month','hour','band']+(['temp'] if adjust else [])
    controls=a[a.exit==0].groupby(keys)[['initial','later']].mean()
    events=a[a.exit==1]
    b=events.join(controls,on=keys,rsuffix='_control',how='inner')
    return dict(available=len(events),matched=len(b),initial_diff=(b.initial-b.initial_control).mean(),
                exit_vpd=b.later.mean(),control_vpd=b.later_control.mean(),
                delta=(b.later-b.later_control).mean(),
                change_diff=((b.later-b.initial)-(b.later_control-b.initial_control)).mean())


if __name__=='__main__':
    rows=[]
    for r in pd.read_csv('lee_obs/gaps/common.csv',dtype={'station':str}).itertuples():
        d=pd.read_csv(Path(sys.argv[1])/'reports'/str(r.year)/f'{r.station}_{r.year}.csv.gz')
        for h in (6,24):
            for adj in (True,False):
                rows.append(dict(station=r.station,year=r.year,horizon=h,temp_match=adj,**follow(d,h,adj)))
    pd.DataFrame(rows).to_csv('lee_obs/gaps/follow.csv',index=False,float_format='%.7f')
