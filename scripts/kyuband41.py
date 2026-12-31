"""Stage 41: keep the smooth blend mean in every 50 m band and region."""
import numpy as np, pandas as pd
from pathlib import Path
from itertools import combinations
out=Path('band41')
out.mkdir(exist_ok=True)
s=pd.read_csv('redis40/stations.csv').set_index('s')
s['level']=s.e//50*50
keys=['b','level']
g=s.groupby(keys)
s['n']=g.blend.transform('size')
s['relative']=s.high*g.blend.transform('sum')/g.high.transform('sum')
s['rank']=s.blend.copy()
for _,v in g:
    ix=v.sort_values('high',kind='stable').index
    s.loc[ix,'rank']=np.sort(v.blend.to_numpy())
s['half']=(s.blend+s.relative)/2
models=['blend','rank','half','relative']
for key in [keys,['b']]:
    a=s.groupby(key)[models].mean()
    drift=a.sub(a.blend,axis=0).abs().max().max()
    print('DATA',key,len(a),drift)
    assert drift<1e-12
assert s[models].min().min()>=0 and s[models].max().max()<=1
assert np.allclose(s.loc[s.n==1,models],s.loc[s.n==1,['blend']].values)
s[models+['b','level','n','ky','hold','e','fog']].to_csv(out/'stations.csv')
hist=pd.read_pickle('g9/pred.pkl')[['s','t','fog']]
hist.s=hist.s.astype('int64')
Y={i:d.set_index('t').fog for i,d in hist.groupby('s')}
prior=pd.read_csv('redis40/pairs.csv')
pairs=[]
for p in prior.itertuples():
    a,b=Y[p.i].align(Y[p.j],join='inner')
    assert len(a)==p.n
    pairs.append([p.i,p.j,p.n,a.mean()-b.mean(),p.blend,p.ranked])
late=pd.read_pickle('later/sample.pkl').reset_index(drop=True)
late.s=late.s.astype('int64')
L=late.groupby(['s','mon','jst'])[['sum','size']].sum()
L=L.loc[L['size']>=10].copy()
L['rate']=L['sum']/L['size']
L=L.reset_index().groupby(['s','jst']).filter(lambda v:len(v)==12)
L=L.groupby('s').filter(lambda v:len(v)>=48)
later=L.groupby('s').rate.mean()
s['later']=later
assert s.later.notna().sum()==187
M={i:d.set_index(['mon','jst']).rate for i,d in L.groupby('s')}
laterpairs=[]
for _,d in s[s.later.notna()].groupby(keys):
    for i,j in combinations(d.index,2):
        a,b=M[i].align(M[j],join='inner')
        if len(a)>=48 and abs(a.mean()-b.mean())>1e-10:
            laterpairs.append([i,j,len(a),a.mean()-b.mean(),np.nan,np.nan])
rows=[]
boot=[]
rng=np.random.default_rng(41)
for period,obs,entries in [('historic','fog',pairs),('transfer','later',laterpairs)]:
    p=pd.DataFrame(entries,columns='i j n truth matched_base matched_rank'.split())
    p['b']=p.i.map(s.b)
    p['dz']=abs(p.i.map(s.e)-p.j.map(s.e))
    for m in models:
        delta=p.i.map(s[m])-p.j.map(s[m])
        p[m]=np.where(abs(delta)<1e-10,.5,(delta*p.truth>0).astype(float))
    if period=='historic':
        assert np.allclose(p.blend,prior.static_blend)
        assert np.allclose(p['rank'],prior.static_ranked)
    p.to_csv(out/(period+'_pairs.csv'),index=False)
    for region,sel in [('kyushu',s.ky),('outside',~s.ky),('held',s.hold),('japan',s.e.notna())]:
        for band,mask in [('all',s.e.notna()),('below600',s.e<600),('above600',s.e>=600),('transition',s.e.between(400,800)),('below50',s.e<50)]:
            d=s[sel&mask&s[obs].notna()]
            q=p[p.i.isin(d.index)&p.j.isin(d.index)]
            for m in models:
                err=100*(d[m]-d[obs]).abs()
                rows.append([period,region,band,m,len(d),d.b.nunique(),(d.n>1).sum(),err.mean(),len(q),q.b.nunique(),100*q[m].mean(),(q.dz<=10).sum(),100*q.loc[q.dz<=10,m].mean(),100*q.matched_base.mean(),100*q.matched_rank.mean()])
                if band!='below600' or not len(q) or m=='blend':continue
                blocks=d.b.unique()
                w=rng.multinomial(len(blocks),np.ones(len(blocks))/len(blocks),5000)
                def sample(x,b):
                    t=x.groupby(b).agg(['size','sum']).reindex(blocks,fill_value=0)
                    return (w@t['sum'].values)/np.where((n:=w@t['size'].values)>0,n,np.nan)
                de=sample(err-100*(d.blend-d[obs]).abs(),d.b)
                dr=sample(100*(q[m]-q.blend),q.b)
                ok=np.isfinite(dr)
                boot.append([period,region,m,*np.quantile(de,[.025,.975]),*np.nanquantile(dr,[.025,.975]),ok.sum(),np.mean((de[ok]<0)&(dr[ok]>0))])
r=pd.DataFrame(rows,columns='period region band model stations blocks multi mae_pp pairs pair_blocks fixed_pct strict_n strict_pct matched_base matched_rank'.split())
r.to_csv(out/'scores.csv',index=False,float_format='%.7f')
pd.DataFrame(boot,columns='period region model mae_lo mae_hi rank_lo rank_hi valid both'.split()).to_csv(out/'intervals.csv',index=False)
print(r[(r.region=='kyushu')&(r.band=='below600')].to_string(index=False))
