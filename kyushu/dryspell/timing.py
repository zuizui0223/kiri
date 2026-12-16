"""Partition replaced hours by JST clock time, not estimated daylight."""
from events import fields
import pandas as pd,numpy as np,sys
d=pd.read_csv('shared/local.csv.gz')
q=pd.read_csv('points.csv.gz').query("region=='Kyushu' and quality!='coarse' and target==0").dropna(subset=['species'])
q=q[~q.species.isin(['Lepisorus microphyllus','Dryopteris maximowicziana'])]
q=q.merge(d[['x','y']].assign(site=np.arange(len(d))),on=['x','y'],validate='many_to_one')
weights=(1/q.groupby('unit').unit.transform('size')).groupby(q.site).sum().reindex(np.arange(len(d)),fill_value=0).values/3799
assert np.isclose(weights.sum(),1)
def measure(v,c,year):
    v,c=[arr.reshape(31,24,-1) for arr in (v,c)]
    ref=c<=.05
    obs=(c>=.25)&(ref.sum(0)>=3)
    clear=(v*ref).sum(0)/np.maximum(ref.sum(0),1)
    rows=[]
    for k in range(24):
        base=v[:,k,:];replace=obs[:,k,:];sub=clear[k]
        counts=[base.sum(0),(base>=.5).sum(0),replace.sum(0),
                (replace&(sub>=.5)).sum(0),(replace&(sub>=1)).sum(0),
                (replace&(base<.5)&(sub>=.5)).sum(0),(replace&(base>=.5)&(sub<.5)).sum(0)]
        rows.append([year,(k+9)%24,*[float(u@weights) for u in counts]])
    out=pd.DataFrame(rows,columns='year jst vpd_sum high_hours replacements reference_high reference_1 added lost'.split()).sort_values('jst')
    out['vpd']=out.pop('vpd_sum')/31
    out.to_csv('dryspell/time_'+year+'.csv',index=False)
    print(year,out.groupby(out.jst.between(9,17))[['high_hours','replacements','reference_high','reference_1','added','lost']].sum().round(3),flush=True)
for year in sys.argv[1:]:
    if year=='2020':
        a=np.load('july.npz')
        measure(a['vpd'],a['cf'],year)
    else:
        f=np.concatenate([fields(f'{year}_08_{i}.npz',d)[1] for i in range(8)])
        measure(f[:,:,1],f[:,:,0],year)
