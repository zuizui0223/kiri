"""Independent period, matched station and never-scored station audits."""
import pandas as pd,numpy as np
from pathlib import Path
out=Path('results');out.mkdir(exist_ok=True)
d=pd.read_csv('prior/fixed.csv')
p=pd.read_csv('prior/sites.csv')
assert len(d)==117 and d.station.is_unique
assert np.allclose(d.uniform-d.base,.19879135716225116)
assert np.allclose(d.full-d.base,d.offset)
for k in ['uniform','full']:
    assert d.groupby('area')[k].rank().equals(d.groupby('area').base.rank())
d=d[d.new].copy()
middle=p[p.label=='middle']
d['fresh']=~d.station.isin(p.station)
d['unseen']=~d.station.isin(middle.station)
d['unseen_area']=~d.area.isin(middle.area)
d['paired']=d.station.isin(middle[middle.window=='day'].station)
m=pd.concat([pd.read_csv(f'obs/metar-{year}.csv.gz') for year in range(2021,2027)],ignore_index=True)
time=pd.to_datetime(m.t,utc=True)+pd.Timedelta(hours=9)
assert set(time.dt.year)==set(range(2021,2027))
mode=time.dt.minute.groupby(m.station).value_counts(normalize=True).groupby(level=0).max()
d['regular']=d.station.map(mode).fillna(0)>=.4
t=time.dt.round('h')
m=m.assign(gap=(t-time).abs().dt.total_seconds(),slot=t,month=t.dt.month,hour=t.dt.hour)
m=m[(m.gap<=900)&m.hour.isin([8,10,11,12,15])&m.month.between(5,10)]
m=m[m.gap==m.groupby(['station','slot']).gap.transform('min')]
h=m.groupby(['station','slot','month','hour'])[['middle','gap']].mean().reset_index()
rows=[];sites=[];boxes=[]
def score(x,tag,period,tol):
    if x.empty:
        print('empty',period,tol,tag)
        return
    keys=['base','uniform','full']
    err=x[keys].sub(x.truth,axis=0)*100
    v=err.abs().groupby(x.area).mean()
    v['n']=x.groupby('area').size()
    v['delta']=v.full-v.uniform
    boxes.append(v.reset_index().assign(panel=tag,period=period,tol=tol))
    test=v.delta.to_numpy()
    idx=np.random.default_rng(132).integers(len(v),size=(20000,len(v)))
    lo,hi=np.quantile(test[idx].mean(1),[.025,.975]) if len(v)>1 else (np.nan,np.nan)
    rows.append(dict(period=period,tol=tol,panel=tag,n=len(x),reports=x.reports.sum(),areas=len(v),multi=(v.n>=2).sum(),base=v.base.mean(),uniform=v.uniform.mean(),full=v.full.mean(),delta=test.mean(),lo=lo,hi=hi,wins=(test<0).sum(),bias=err.full.groupby(x.area).mean().mean(),site_delta=(err.full.abs()-err.uniform.abs()).mean()))
for tol in [5,15]:
    for period in ['2021-26','2021-23','2024-26','2021','2022','2023','2024','2025','2026']:
        a=int(period[:4]);b=int('20'+period[-2:])
        z=h[(h.gap<=60*tol)&h.slot.dt.year.between(a,b)]
        bins=z.groupby(['station','month','hour'])
        n=bins.size().groupby(level=0).agg(['size','min','sum'])
        n=n[(n['size']==30)&(n['min']>=5)]
        avg=bins.middle.mean().groupby(level=[0,2]).mean().unstack()
        y=(avg[8]+(avg[10]+avg[11])/2+avg[12]+avg[15])/4
        q=d[d.station.isin(n.index)].copy()
        q['truth']=q.station.map(y)
        q['reports']=q.station.map(n['sum'])
        q['years']=q.station.map(z.slot.dt.year.groupby(z.station).nunique())
        assert q.truth.notna().all()
        for k in ['uniform','full']:
            assert q.groupby('area')[k].rank().equals(q.groupby('area').base.rank())
        sites.append(q.assign(period=period,tol=tol))
        for tag,x in [('fresh',q[q.fresh]),('unseen',q[q.unseen]),('unseen_area',q[q.unseen_area]),('all',q),('paired',q[q.paired]),('regular_fresh',q[q.regular&q.fresh]),('all_years',q[q.years==6]),('multi',q[q.groupby('area').station.transform('size')>=2])]:
            if period=='2021-26' or tag in ['all','unseen','fresh']:score(x,tag,period,tol)
r=pd.DataFrame(rows)
print(r[r.period=='2021-26'].round(4).to_string(index=False))
for name,x in [('summary',r),('sites',pd.concat(sites)),('boxes',pd.concat(boxes))]:
    x.to_csv(out/(name+'.csv'),index=False)
