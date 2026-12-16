"""Run with plan.csv and column0-7.npz in cwd, previous artifacts in parent."""
import numpy as np,pandas as pd
from pathlib import Path
from hashlib import sha256
plan=pd.read_csv('plan.csv',parse_dates=['slot'])
files=[Path('plan.csv')]+[Path(f'column{i}.npz') for i in range(8)]
arrays=[np.load(p) for p in files[1:]]
def cat(name):return np.concatenate([a[name] for a in arrays])
t=pd.to_datetime(cat('slot'),utc=True)
Z,C,T=[cat(k)[:,::-1].astype(float) for k in ['z','cf','T']]
assert len(set(t))==len(t)==246 and set(t)==set(plan.slot)
assert np.all(np.diff(Z)>0) and np.all(np.isfinite(Z+T+C)) and C.min()>=0 and C.max()<=1.00001
H=2370.
assert Z[:,0].max()<H-500 and Z[:,-1].min()>H+1000
def interp(X,h):return np.array([np.interp(h,z,x) for z,x in zip(Z,X)])
p=pd.DataFrame(dict(slot=t,lowest=Z[:,0],ceiling=Z[:,-1],cf=interp(C,H),cf0=C[:,0]))
# Maximum rise over 300 m with both endpoints between 1000 m and station height
starts=np.arange(1000,2071,10)
rise=np.stack([interp(T,x+300)-interp(T,x) for x in starts],axis=1)
p['rise']=rise.max(1)
p['inv']=p.rise>=1
p['inv_mid']=starts[rise.argmax(1)]+150
p['below_max']=np.where(Z<H,C,0).max(1)
p['above_max']=np.where(Z>H,C,0).max(1)
raw=Path('../16611130362/surface_route_pairs.csv.gz')
def read(f):
    files.append(f)
    a=pd.read_csv(f,parse_dates=['slot'],dtype={'STATION':str})
    return a[a.STATION=='60010099999']
u=read(raw)
pred=pd.concat([read(Path(f'../{i}/predictions.csv.gz')).assign(phase=k) for i,k in [(16983270310,'night'),(16982880216,'day')]])
assert set(pred.slot)==set(plan.loc[plan['sample']=='test','slot']) and pred.fog.sum()==0
check=p.merge(u,on='slot',validate='one_to_one')
assert len(check)==148 and check.era5_cloud_fraction_at_2m.isna().all()
assert np.allclose(check.lowest-2368,check.era5_lowest_height_offset_m,atol=.02)
assert np.allclose(check.cf0,check.era5_lowest_cloud_fraction,atol=.0002)
rows=[];matches=[];diagnostics=[]
for cut in [.1,.25,.5]:
    b=p.below_max>=cut
    a=p.above_max>=cut
    p['contact']=p.cf>=cut
    p['state']=np.select([p.contact,b&a,b,a],['contact','gap','below','above'],default='clear')
    # Interpolate threshold crossing on upper flank of highest lower layer.
    tops=[]
    for z,c in zip(Z,C):
        inds=np.where((z<H)&(c>=cut))[0]
        if not len(inds) or np.interp(H,z,c)>=cut: tops.append(np.nan);continue
        j=inds[-1]
        tops.append(z[j]+(cut-c[j])*(z[j+1]-z[j])/(c[j+1]-c[j]))
    p['gap_m']=H-np.array(tops)
    assert (p.gap_m.dropna()>0).all()
    test=pred.merge(p,on='slot',validate='one_to_one')
    for phase,s in test.groupby('phase'):
        for key,w in [('all',s),*s.groupby('state')]:
            rows.append([cut,phase,key,len(w),w.inv.sum(),w.cf.mean(),w.gap_m.median() if w.gap_m.notna().any() else np.nan,
                         w.base.mean(),w.cloud.mean(),w.physical.mean(),(w.base**2).sum()/(s.base**2).sum()])
    off=plan[plan['sample']=='off'].merge(p,on='slot',validate='many_to_one')
    assert off.pair.nunique()==33 and off.groupby('pair').fog.sum().eq(1).all()
    off['below']=off.state.eq('below')
    off['low_any']=off.below_max>=cut
    off['low_inv']=off.below&off.inv
    off['date']=off.slot.dt.date
    for var in ['contact','below','low_any','low_inv','inv','cf','rise']:
        case=off[off.fog==1].set_index('pair')
        neg=off[off.fog==0].groupby('pair')[var].mean()
        diff=case[var].astype(float)-neg
        byday=diff.groupby(case.date).agg(['sum','size']).values
        boot=np.random.default_rng(616).choice(byday,(9999,len(byday)),axis=0).sum(1)
        matches.append([cut,var,case[var].mean(),neg.mean(),diff.mean(),*np.quantile(boot[:,0]/boot[:,1],[.025,.975])])
    if cut==.25:
        for k,w in [('fog',off[off.fog==1]),('controls',off[off.fog==0]),*test.groupby('phase')]:
            for key,q in w.groupby('state'):
                diagnostics.append([k,key,len(q),q.slot.nunique(),q.inv.sum(),q.rise.mean(),q.cf.mean()])
def save(rows,cols,path):
    a=pd.DataFrame(rows,columns=cols.split())
    a.to_csv(path+'.csv',index=False,float_format='%.8f')
    if 'cut' in a: print(a[a.cut==.25].round(4).to_string(index=False))
save(rows,'cut phase state n inversions cf gap_m_median base cloud physical brier_share','prediction')
save(matches,'cut metric fog control diff low high','matched')
save(diagnostics,'panel state n distinct inversions mean_rise mean_cf','states')
print(Z[:,0].mean(),Z[:,-1].min(),Z[:,-1].max())
Path('inputs.sha256').write_text(''.join(sha256(f.read_bytes()).hexdigest()+'  '+str(f)+'\n' for f in files))

# Conditional choice within 1 fog + 3 matched controls, hold entire months out.
from scipy.optimize import minimize
from scipy.special import logsumexp
o=off.sort_values(['pair','fog'],ascending=[True,False])
assert np.all(o.fog.values.reshape(-1,4)==[1,0,0,0])
month=o.slot.dt.month.values.reshape(-1,4)
assert (month==month[:,[0]]).all()
month=month[:,0]
results=[]
for cols in [['below_max'],['cf'],['rise'],['cf','rise'],['cf','below_max','rise']]:
    A=o[cols].values.reshape(-1,4,len(cols))
    loss=np.zeros(len(A));rank=loss.copy()
    for k in np.unique(month):
        tr=month!=k
        x=A/A[tr].std(axis=(0,1))
        def fun(b):
            z=x[tr]@b
            return (logsumexp(z,axis=1)-z[:,0]).sum()+.5*(b@b)
        fit=minimize(fun,np.zeros(len(cols)),method='BFGS',tol=1e-5)
        assert fit.success
        z=x[~tr]@fit.x
        loss[~tr]=logsumexp(z,axis=1)-z[:,0]
        rank[~tr]=((z[:,[0]]>z[:,1:])+.5*(z[:,[0]]==z[:,1:])).mean(1)
    if cols==['cf']:ref=loss.copy()
    results.append(('+'.join(cols),loss,rank))
out=[]
for name,loss,rank in results:
    diff=ref-loss
    v=pd.DataFrame({'m':month,'d':diff}).groupby('m').d.agg(['sum','size']).values
    boot=np.random.default_rng(619).choice(v,(9999,len(v)),axis=0).sum(1)
    out.append([name,len(v),loss.mean(),rank.mean(),diff.mean(),*np.quantile(boot[:,0]/boot[:,1],[.025,.975])])
r=pd.DataFrame(out,columns='features months loss concordance gain_vs_cf low high'.split())
r.to_csv('choice.csv',index=False,float_format='%.8f')
print(r.round(4).to_string(index=False))
# No reuse sensitivity: give each distinct comparison report equal weight.
distinct=off.drop_duplicates('slot').copy()
distinct['contact25']=distinct.cf>=.25
print(distinct.groupby('fog')[['cf','contact25','inv','rise']].mean())
distinct.groupby('fog')[['cf','contact25','inv','rise']].mean().to_csv('unique.csv',float_format='%.8f')
