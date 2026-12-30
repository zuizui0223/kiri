"""Fixed process proxy on archived out-of-region forecasts. No fit."""
import numpy as np
import pandas as pd
from pathlib import Path
from scipy.special import expit,logit
from scipy.stats import rankdata
import realfog7 as r

out=Path('report')
out.mkdir(exist_ok=True)
g=pd.read_pickle('t7/st.pkl')
d=pd.read_pickle('g9/pred.pkl')
d=d.loc[~d.hold & (d.e<600)].copy()
assert d.s.nunique()==212 and d.b.nunique()==68 and d.p.notna().all()
d['t']=d.t.astype('datetime64[ns]')
ix=np.flatnonzero(g.s.isin(d.s))
g=g.iloc[ix].reset_index(drop=True)
sec=g[[f'k{i}' for i in range(16)]].to_numpy()-g.e.to_numpy()[:,None]
slopes=np.clip(sec/500,0,1).mean(axis=1)
opening=np.clip(1-sec/150,0,1)
# ERA5 columns on the station network, never visibility, supply the upwind gradient.
lat,lon=g.lat.to_numpy(),g.lon.to_numpy()
dx=(lon[None,:]-lon[:,None])*111.2*np.cos(np.radians(lat[:,None]))
dy=(lat[None,:]-lat[:,None])*111.2
dist=np.hypot(dx,dy)
neighbours=[np.flatnonzero((z>=25)&(z<=150)) for z in dist]
clip=lambda a: np.clip(a,0,1)
parts=[]
for path in sorted(Path('e7').rglob('st_*.npz')):
    with np.load(path) as z:
        assert (z['s'][ix]==g.s.to_numpy()).all()
        t=z['t'].astype('datetime64[ns]')
        X={k:z[k][:,ix] for k in z.files if k.startswith('e_')}
    m=r.met(X,dict(zs=r.zsurf(X)),g.e.to_numpy(),g.lat.to_numpy(),g.lon.to_numpy(),t)
    u,v=X['e_u10'],X['e_v10']
    a=np.arctan2(u,v)
    alignment=np.maximum(0,np.cos(a[...,None]-np.arange(16)*np.pi/8))
    exit_fraction=(opening*alignment).sum(-1)/alignment.sum(-1)
    speed=np.hypot(u,v)
    cold=np.clip(-m['skin']/3,0,1)
    entry=slopes*cold*np.clip(-m['dt6']/4,0,1)/(1+speed/3)
    loss=exit_fraction*(1+speed/3)/(1+np.maximum(m['inv'],0)/3)
    cloud=1-(1-X['e_lcc'])*(1-X['e_mcc'])*(1-X['e_hcc'])
    solar=clip(m['sun'])*(1-.75*clip(cloud))*clip((m['dt6']+m['skin'])/5)
    mix=clip(speed/6)*clip(X['e_blh']/600)/(1+np.maximum(m['inv'],0)/2)
    td=X['e_d2m']-273.15
    vap=611.2*np.exp(17.67*td/(td+243.5))
    q=622*vap/(X['e_sp']-.378*vap)
    adv=np.zeros_like(speed)
    support=np.zeros_like(speed,dtype=bool)
    for j,k in enumerate(neighbours):
        if not len(k): continue
        along=-(u[:,j,None]*dx[j,k]+v[:,j,None]*dy[j,k])/dist[j,k]
        weight=np.maximum(along-.707107*speed[:,j,None],0)/dist[j,k]
        # g/kg lost over 3 h under steady flow, using the directional humidity gradient.
        dq=(q[:,j,None]-q[:,k])*along*10.8/dist[j,k]
        support[:,j]=weight.sum(1)>0
        adv[:,j]=clip((dq*weight).sum(1)/np.maximum(weight.sum(1),1e-10)/2)
    part=pd.DataFrame(dict(s=np.tile(g.s,len(t)),t=np.repeat(t,len(g)),
        solar=solar.ravel(),mix=mix.ravel(),adv=adv.ravel(),support=support.ravel(),
        inv=m['inv'].ravel(),entry=entry.ravel(),loss=loss.ravel(),
        moist=np.exp(-np.maximum(m['dpd'],0)/3).ravel()))
    parts.append(part)
w=pd.concat(parts).sort_values(['s','t']).reset_index(drop=True)
assert len(parts)==14 and w.t.nunique()==15584
gap=(w.s!=w.s.shift()) | (w.t.diff()!=pd.Timedelta(hours=3))
stable=w.inv>0
w['hours']=3*stable.groupby((gap|~stable).cumsum()).cumsum()
# Carry previous storage only across observed, consecutive inversion samples.
pool=np.zeros(len(w))
for lag in range(8):
    pool=np.where(stable,w.entry+np.where(gap,0,np.roll(pool,1))*np.exp(-w.loss),0)
w['delta']=w.moist*np.tanh(pool/2)*np.minimum(w.hours/9,1)
assert np.isfinite(w.delta).all() and (w.loc[~stable,'delta']==0).all()
d=d.merge(w[['s','t','delta','solar','mix','adv','support']],how='left',validate='1:1')
assert d.delta.notna().all()
d['cold']=expit(logit(d.p)+d.delta)
terms=['solar','mix','adv']
assert np.isfinite(d[terms]).all().all()
print('upwind coverage',d.support.mean(),d.loc[d.e>=200,'support'].mean())
for model,omit in [('full',None),('no_sun','solar'),('no_mix','mix'),('no_adv','adv')]:
    sink=d[[c for c in terms if c!=omit]].sum(axis=1)
    d[model]=expit(logit(d.p)+d.delta-sink)
assert (d.full<=d.cold+1e-7).all()
models=['p','cold','full','no_sun','no_mix','no_adv']
keys=['s','mon','jst']
pred=d.groupby(keys)[models].mean()
obs=pd.read_pickle('later/sample.pkl')
meta=d[['s','e','pos','b']].drop_duplicates().set_index('s')
rows=[]
def evaluate(x,period):
    for name,mask in [('low',x.e<600),('mid',x.e>=200),('plain',x.e<200)]:
        q=x[mask]
        if len(q)<3:continue
        values=q[['obs']+models].to_numpy()
        def score(y):
            mae=100*np.abs(y[:,1:]-y[:,:1]).mean(0)
            rho=np.corrcoef(rankdata(y,axis=0).T)[0,1:]
            return np.array([mae,rho])
        mae,rho=score(values)
        row=dict(period=period,group=name,n=len(q),blocks=q.b.nunique(),obs=100*q.obs.mean())
        for j,m in enumerate(models):
            row[m+'_mae']=mae[j]
            row[m+'_rho']=rho[j]
            row[m+'_mean']=100*q[m].mean()
        row.update(gain=mae[0]-mae[2],rank_gain=rho[2]-rho[0])
        if period in ('pooled','historic') and q.b.nunique()>=5:
            groups=list(q.groupby('b').indices.values())
            rng=np.random.default_rng(902)
            boot=[]
            for _ in range(3000):
                ids=np.concatenate([groups[i] for i in rng.integers(len(groups),size=len(groups))])
                m,rh=score(values[ids])
                boot.append([m[0]-m[2],rh[2]-rh[0]])
            (row['lo'],row['rlo']),(row['hi'],row['rhi'])=np.nanquantile(boot,[.025,.975],axis=0)
        rows.append(row)
        print(period,name,len(q),mae.round(5),rho.round(5),flush=True)
hist=d.groupby(['s','jst'])[models+['fog']].mean().groupby('s').mean().rename(columns={'fog':'obs'}).join(meta)
evaluate(hist,'historic')
for year in ['pooled',*sorted(obs.year.unique())]:
    o=obs if year=='pooled' else obs[obs.year==year]
    a=pred.join(o.groupby(keys)[['sum','size']].sum(),how='inner')
    a=a[a['size']>=10].copy()
    a['obs']=a['sum']/a['size']
    h=a.reset_index().groupby(['s','jst']).filter(lambda x:len(x)==12)
    x=h.groupby('s')[['obs']+models].mean().join(meta)
    x=x[h.groupby('s').size()>=48]
    print(year,len(x))
    if year=='pooled':
        assert len(x)==187 and (x.e>=200).sum()==14
        x.to_csv(out/'sites.csv')
    if len(x):evaluate(x,year)
scores=pd.DataFrame(rows)
assert abs(scores.query("period=='pooled' and group=='mid'").cold_mae.iloc[0]-.776722)<1e-5
scores.to_csv(out/'scores.csv',index=False)
