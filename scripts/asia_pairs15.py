"""Matched overseas validation. Keep offsets and controls independent of evaluation years."""
from pathlib import Path
import pandas as pd,numpy as np
out=Path('out');out.mkdir(exist_ok=True)
def read(c):
    p=pd.read_csv(c+'/predictions.csv',dtype={'id':str})
    q=np.load(c+'/px.npz')
    def relief(r):
        v=((q['i'].astype(float)-r.i)**2+((q['j'].astype(float)-r.j)*np.cos(np.deg2rad(r.lat)))**2)<(20/.555)**2
        return np.ptp(np.percentile(q['z'][v],[5,95]))
    p['relief20']=p.apply(relief,axis=1)
    m=pd.concat([pd.read_csv(f,dtype={'id':str}) for f in sorted(Path(c).glob('obs*.csv.gz'))])
    return p,m.merge(p[['station','id']],on='id',validate='m:1')
parts=[read(c) for c in ['korea','china']]
d=pd.concat([v[0] for v in parts],ignore_index=True)
assert d.station.is_unique and not d[['box','station']].duplicated().any()
old=pd.concat([v[1] for v in parts],ignore_index=True)
old.slot=pd.to_datetime(old.slot,utc=True)
new=pd.concat([pd.read_csv(f) for f in sorted(Path('recent').glob('new*.csv.gz'))],ignore_index=True)
new.slot=pd.to_datetime(new.slot,utc=True)
# Replace the partial 2025 archive with GHCNh only for fully updated series.
m=pd.concat([old[old.slot.dt.year<=2024],new],ignore_index=True)
m=m[m.gap==m.groupby(['station','slot']).gap.transform('min')]
m=m.groupby(['station','slot']).truth.mean().reset_index()
m['year']=m.slot.dt.year;m['month']=m.slot.dt.month;m['hour']=m.slot.dt.hour

from itertools import combinations
d=d.dropna(subset=['base']).set_index('station')
d['pi57']=d.base+.57*d.warm_high
d['area57']=d.base+.57*d.groupby('box').warm_high.transform('mean')
models=['base','uniform','full','pi57','area57']
assert d[models].apply(lambda x:x.between(0,1)).all().all()
results=[]
for period,years in [('available',range(2021,2027)),('six',range(2021,2027)),('late',[2026]),('early',range(2021,2024))]:
    w=m[m.year.isin(years)].pivot(index='slot',columns='station',values='truth')
    for box,g in d[d.index.isin(w.columns)].groupby('box'):
        for a,b in combinations(g.index,2):
            z=w[[a,b]].dropna()
            if period!='available' and len(set(zip(z.index.year,z.index.month)))!=6*len(years):continue
            bins=z.groupby([z.index.month.rename('m'),z.index.hour.rename('h')])
            if len(bins)!=30 or bins.size().min()<5:continue
            v=bins.mean().groupby(level=1).mean()
            truth=(v.loc[8]+.5*(v.loc[10]+v.loc[11])+v.loc[12]+v.loc[15])/4
            p=g.loc[[a,b]]
            row=dict(period=period,box=box,a=a,b=b,n=len(z),min_elev=p.elev.min(),obs_a=truth[a],obs_b=truth[b],observed=np.sign(truth[a]-truth[b]))
            for k in models:
                row[k]=100*(p[k]-truth).abs().mean()
                row[k+'_rank']=np.sign(p.loc[a,k]-p.loc[b,k])
            assert row['base_rank']==row['uniform_rank']==row['full_rank']==row['area57_rank']
            results.append(row)
r=pd.DataFrame(results)
r.to_csv(out/'pairs.csv',index=False)
rows=[]
for period,g in r.groupby('period'):
    for label,z in [('all',g),('high',g[g.min_elev>=500])]:
        if z.empty:continue
        a=z.groupby('box')[models].mean()
        rows.append(dict(period=period,panel=label,boxes=len(a),pairs=len(z),sites=len(set(z.a)|set(z.b)),**a.mean().to_dict(),wins=((a.full-a.uniform)<-1e-10).sum(),area57_wins=((a.area57-a.uniform)<-1e-10).sum(),pi57_changed=(z.pi57_rank!=z.base_rank).sum(),base_correct=(z.base_rank==z.observed).sum(),pi57_correct=(z.pi57_rank==z.observed).sum()))
t=pd.DataFrame(rows)
print(t.to_string(index=False))
t.to_csv(out/'summary.csv',index=False)
