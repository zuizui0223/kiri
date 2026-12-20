"""Matched-hour hindcast. profile_at copied from Kiri MCI beta freeze."""
from pathlib import Path
import pandas as pd,numpy as np
from scipy.stats import spearmanr,rankdata
from sklearn.metrics import roc_auc_score,average_precision_score
import itertools
def profile_at(h, c, z, chunk=2_000_000):
    """Interpolate gathered profiles to target heights.
    h, c: (L, M) heights and values, top->bottom, one profile per target.
    z: (M,) target heights.
    Returns value (M,), below (M,) [z under the lowest level: lowest value used],
    above (M,) [z over the top level read: NaN].
    """
    h = np.asarray(h, np.float32)[::-1]; c = np.asarray(c, np.float32)[::-1]   # bottom->top
    L, M = h.shape
    out = np.full(M, np.nan, np.float32)
    below = np.zeros(M, bool); above = np.zeros(M, bool)
    for s in range(0, M, chunk):
        e = min(M, s + chunk)
        hh, cc, zz = h[:, s:e], c[:, s:e], np.asarray(z[s:e], np.float32)
        i = (hh < zz).sum(axis=0)
        j = np.clip(i, 1, L - 1)
        a = np.arange(e - s)
        lo, hi = hh[j - 1, a], hh[j, a]
        va, vb = cc[j - 1, a], cc[j, a]
        with np.errstate(invalid="ignore", divide="ignore"):
            v = va + (vb - va) * (zz - lo) / (hi - lo)
        b = i == 0
        u = i >= L
        v = np.where(b, cc[0, a], v)
        v = np.where(u, np.nan, v)
        out[s:e] = v; below[s:e] = b; above[s:e] = u
    return out, below, above



out=Path('results/historic_mci')
out.mkdir(exist_ok=True,parents=True)
names=['伊吹山','剣山','阿蘇山','奥日光']
obs=pd.read_csv('results/mount_archive/common_jst.csv',parse_dates=['t']).set_index('t')
ts=[];data=[]
for part in range(16):
    with np.load(f'profiles/hist{part}.npz') as f:
        assert np.array_equal(f['levels'],np.arange(109,138))
        if part==0:sites=f['sites'];corners=f['corners']
        assert np.array_equal(sites,f['sites']) and np.array_equal(corners,f['corners'])
        ts.extend(f['t']);data.append(f['data'])
idx=np.argsort(ts)
t=pd.DatetimeIndex(ts)[idx]+pd.Timedelta(hours=9)
assert len(t)==t.nunique()==1769 and t.equals(obs.index)
v=obs[['v_'+s for s in names]].values
w=obs[['w_'+s for s in names]].values
y=((v<1000)&(w>=42)&(w<=49)).astype(int)
assert y.sum(0).tolist()==[423,236,136,73]
h,c=np.concatenate(data)[idx].transpose(1,0,2,3,4)
assert np.isfinite(h).all() and np.isfinite(c).all() and (np.diff(h,axis=-1)<0).all()
print('min top margin',np.min(h[:,:,:,0]-np.ceil(sites[:,2,None]/50)*50))
assert (h[:,:,:,0]>np.ceil(sites[:,2,None]/50)*50).all()
weight=np.prod(1-np.abs(sites[:,None,:2]-corners)*4,axis=2)
assert np.allclose(weight.sum(1),1) and weight.min()>=0
def sample(z):
    z=np.broadcast_to(z[:,None],h.shape[:-1]).flatten()
    val,below,above=profile_at(h.reshape(-1,29).T,c.reshape(-1,29).T,z)
    assert not above.any()
    return np.array([(k.reshape(h.shape[:-1])*weight).sum(2) for k in (val,below)])
z=sites[:,2]
base=np.floor(z/50)*50
frac=(z-base)/50
p,below=sample(base)*(1-frac)+sample(base+50)*frac
direct=sample(z)[0]
assert np.isfinite(p).all() and p.min()>=0 and p.max()<=1.00001
p=p.clip(0,1)
for i in range(0,len(t),101):
    for j in range(4):
        def ref(alt):
            return sum(weight[j,k]*np.interp(alt,h[i,j,k,::-1],c[i,j,k,::-1]) for k in range(4))
        assert abs(p[i,j]-np.interp(z[j],[base[j],base[j]+50],[ref(base[j]),ref(base[j]+50)]))<1e-6
pd.DataFrame(dict(jst=t.repeat(4),site=np.tile(names,len(t)),visibility=v.ravel(),weather=w.ravel(),fog=y.ravel(),mci=p.ravel(),below=below.ravel(),direct=direct.ravel())).to_csv(out/'pred.csv.gz',index=False)
rows=[];spatial=[]
def score(label,yy,pp,sel):
    yy=yy[sel];pp=pp[sel]
    for j,name in enumerate(names+['pooled']):
        a,b=(yy[:,j],pp[:,j]) if j<4 else (yy.ravel(),pp.ravel())
        pred=b>=.5
        rows.append(dict(test=label,site=name,n=len(b),fog=a.sum(),obs=a.mean(),mci=b.mean(),bias=b.mean()-a.mean(),auc=roc_auc_score(a,b),ap=average_precision_score(a,b),brier=np.mean((a-b)**2),recall=pred[a==1].mean(),precision=a[pred].mean() if pred.any() else np.nan,below=below[sel,j].mean() if j<4 else below[sel].mean()))
    for k in (4,3):
        a,b=yy[:,:k].mean(0),pp[:,:k].mean(0)
        rho=spearmanr(a,b).statistic
        perm=np.mean([abs(spearmanr(a,q).statistic)>=abs(rho)-1e-9 for q in itertools.permutations(b)])
        spatial.append(dict(test=label,stations=k,rho=rho,p_exact=perm,mae=np.abs(a-b).mean(),rmse=np.sqrt(np.mean((a-b)**2)),order='>'.join(names[i] for i in np.argsort(-b))))
allrows=np.ones(len(t),bool)
score('main',y,p,allrows)
score('direct',y,direct,allrows)
score('visibility',1*(v<1000),p,allrows)
for yr in (1983,1984,1985):score(str(yr),y,p,t.year==yr)
for hr in (9,15):score('h'+str(hr),y,p,t.hour==hr)
for key,r in [('site',rows),('space',spatial)]:
    df=pd.DataFrame(r)
    print(df.head(5 if key=='site' else 16).round(5).to_string(index=False))
    df.to_csv(out/(key+'.csv'),index=False)

rng=np.random.default_rng(1983)
months=t.to_period('M')
groups=[np.flatnonzero(months==m) for m in months.unique()]
assert len(groups)==36
boots=[]
for rep in range(2000):
    ix=np.concatenate([groups[u] for u in rng.integers(36,size=36)])
    a=y[ix];b=p[ix]
    vals=[np.mean(abs(a.mean(0)-b.mean(0))),np.array_equal(np.argsort(-b.mean(0)),np.arange(4))]
    for j in range(4):
        mask=a[:,j].astype(bool)
        n=mask.sum()
        vals.append((rankdata(b[:,j])[mask].sum()-n*(n+1)/2)/(n*(len(ix)-n)))
    boots.append(vals)
df=pd.DataFrame(boots,columns=['mae','ordered']+names)
print('order stability',df.ordered.mean())
q=df.drop(columns='ordered').quantile([.025,.975])
print(q)
q.to_csv(out/'interval.csv')
