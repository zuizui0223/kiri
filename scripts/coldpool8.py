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
    part=pd.DataFrame(dict(s=np.tile(g.s,len(t)),t=np.repeat(t,len(g)),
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
d=d.merge(w[['s','t','delta']],how='left',validate='1:1')
assert d.delta.notna().all()
d['cold']=expit(logit(d.p)+d.delta)
keys=['s','mon','jst']
pred=d.groupby(keys)[['p','cold']].mean()
obs=pd.read_pickle('later/sample.pkl')
print('available',obs.groupby('year')['size'].sum().to_dict())
meta=d[['s','e','pos','b']].drop_duplicates().set_index('s')
rows=[]
for year in ['pooled',*sorted(obs.year.unique())]:
    o=obs if year=='pooled' else obs[obs.year==year]
    o=o.groupby(keys)[['sum','size']].sum()
    a=pred.join(o,how='inner')
    a=a[a['size']>=10].copy()
    a['obs']=a['sum']/a['size']
    a=a.reset_index()
    h=a.groupby(['s','jst']).filter(lambda x:len(x)==12)
    x=h.groupby('s')[['obs','p','cold']].mean().join(meta)
    x=x[h.groupby('s').size()>=48]
    print(year,len(x),flush=True)
    if year=='pooled':
        x.to_csv(out/'sites.csv')
    for name,mask in [('low',x.e<600),('mid',x.e>=200),('plain',x.e<200),('basin',x.pos<.35)]:
        q=x[mask]
        if len(q)<3: continue
        Y=q[['obs','p','cold']].to_numpy()
        def score(y):
            mae=100*np.abs(y[:,1:]-y[:,:1]).mean(0)
            rho=np.corrcoef(rankdata(y,axis=0).T)[0,1:]
            return [*mae,*rho,mae[0]-mae[1],rho[1]-rho[0]]
        z=score(Y)
        row=dict(year=year,group=name,n=len(q),blocks=q.b.nunique(),records=h[h.s.isin(q.index)]['size'].sum(),
                 **dict(zip(['old','new','rho0','rho','gain','rank_gain'],z)))
        if year=='pooled' and q.b.nunique()>=5:
            groups=list(q.groupby('b').indices.values())
            rng=np.random.default_rng(802)
            boot=np.array([score(Y[np.concatenate([groups[i] for i in rng.integers(len(groups),size=len(groups))])])[-2:] for _ in range(3000)])
            (row['lo'],row['rlo']),(row['hi'],row['rhi'])=np.nanquantile(boot,[.025,.975],axis=0)
        rows.append(row)
pd.DataFrame(rows).to_csv(out/'scores.csv',index=False)
print(pd.DataFrame(rows).round(6).to_string(index=False))
assert any(x['year']=='pooled' and x['group']=='low' for x in rows)
