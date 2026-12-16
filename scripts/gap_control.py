"""Compare joint exposure with atmospheric dryness alone on the same grid."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from scripts.fog_gaps import deficit, streak


def control(root):
    rows=[]
    for r in pd.read_csv('lee_obs/gaps/common.csv',dtype={'station':str}).itertuples():
        d=pd.read_csv(root/'reports'/str(r.year)/f'{r.station}_{r.year}.csv.gz')
        v=deficit(d.t_K.to_numpy(),d.td_K.to_numpy())
        clear=d.fog.to_numpy()==0
        for threshold in [.5,1.,1.5]:
            dry=v>=threshold
            joint=streak(clear & dry)
            end=int(joint.argmax())
            length=int(joint[end])
            assert length==getattr(r,f'v{int(threshold*10)}_run_lo')
            first=end-length+1
            actual=pd.to_datetime(d.time.iloc[first:end+1],utc=True)
            rows.append(dict(station=r.station,year=r.year,kpa=threshold,
                             dry_slots=dry.sum(),dry_max=streak(dry).max(),
                             joint_max=length,first=actual.iloc[0] if length else None,
                             last=actual.iloc[-1] if length else None,
                             bad_links=(~actual.diff().iloc[1:].dt.total_seconds().between(1800,5400)).sum(),
                             dry_after72=((streak(clear)>=72)&dry).sum(),
                             dry_with_fog=(dry & (d.fog==1)).sum()))
    return pd.DataFrame(rows)


if __name__=='__main__':
    control(Path(sys.argv[1])).to_csv('lee_obs/gaps/control.csv',index=False)
