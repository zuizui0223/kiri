"""Compare coverage-based and uniform station designs using frozen calibration fits."""
import itertools
import numpy as np
import pandas as pd
from pathlib import Path
from scipy.spatial.distance import cdist

out=Path('results/station_coverage')
out.mkdir(parents=True, exist_ok=True)
features=pd.read_csv('inputs/frozen.csv.gz').groupby(['reg','station'])[['elev','mci']].mean()
errors=pd.read_csv('results/station_count/errors.csv')
rows=[]
for region,group in features.groupby(level='reg'):
    raw=group.droplevel('reg').sort_index()
    coords=(raw-raw.min())/(raw.max()-raw.min())
    dist=pd.DataFrame(cdist(coords,coords),index=coords.index,columns=coords.index)
    highest=raw.elev.idxmax()
    for target in ['network',*raw.index]:
        candidates=[s for s in raw.index if s!=target]
        for count in [1,2,3]:
            choices=[]
            for chosen in itertools.combinations(candidates,count):
                # All geographical locations, including a held-out summit, are known.
                nearest=dist[list(chosen)].min(axis=1)
                covered=coords.loc[list(chosen)]
                edges=(covered.min()**2+(1-covered.max())**2).sum()
                choices.append((nearest.max(),nearest.mean(),edges,'+'.join(chosen)))
            panels=errors[(errors.region==region)&(errors['count']==count)]
            if target!='network':
                panels=panels[panels.test==target]
            panel_mae=panels.groupby('chosen').error.mean()
            assert len(panel_mae)==len(choices)
            for rule in ['minimax','range']:
                best=min(choices,key=lambda x:(x[0],x[1],x[2],x[3]) if rule=='minimax' else (x[2],x[0],x[1],x[3]))[-1]
                loss=panel_mae[best]
                held=panels.loc[panels.chosen==best,'test']
                matched=panels[panels.test.isin(held)].groupby('test').error.mean().mean()
                rows.append([region,rule,target,target==highest,count,len(choices),best,loss,panel_mae.mean(),matched,(panel_mae>loss+1e-10).mean()])
table=pd.DataFrame(rows,columns='region rule target highest count combinations selected mae random matched share_worse'.split())
table.to_csv(out/'designs.csv',index=False)
print('BEGINDATA');print(table.to_csv(index=False));print('ENDDATA')
features.to_csv(out/'features.csv')
print('BEGINFEATURES');print(features.to_csv());print('ENDFEATURES')
