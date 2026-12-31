"""Fixed 400–800 m transition. Neither archived predictions nor held labels enter fitting."""
import numpy as np, pandas as pd
from pathlib import Path
from itertools import combinations
from sklearn.ensemble import HistGradientBoostingClassifier
import realfog7 as r, realfog_fit2 as f
out=Path('redis40');out.mkdir(exist_ok=True)
g=pd.read_pickle('t7/st.pkl')
D=pd.read_pickle('g9/pred.pkl')[['s','t','b','hold','fog']].copy()
D['t']=D.t.astype('datetime64[ns]')
assert D.loc[D.hold,'s'].nunique()==46 and D.groupby('b').hold.nunique().max()==1
K=g[[f'k{i}' for i in range(18)]].to_numpy(float)
z=g.e.to_numpy(float)
common='dpd ws rain sun'.split()
low=common+' skin dt6 dd6 inv blh sstd sea10 coast basin rad marine'.split()
high=common+' rh rh_hi cc lw cbz lclz lift rise contact upslope'.split()
frames=[]
for file in sorted(Path('e7').rglob('st_*.npz')):
    X=dict(np.load(file))
    assert (X['s']==g.s.values).all()
    F=f.era(X,z[None])
    F['zs']=r.zsurf(X)
    F.update(r.met(X,F,z,g.lat.to_numpy(float),g.lon.to_numpy(float),X['t']))
    F.update({k:np.asarray(v) for k,v in r.shape(g,z).items()})
    F['lift'],F['rise']=f.wind(F['u'],F['v'],np.broadcast_to(K[:,:16],(*F['u'].shape,16)),K[:,16],K[:,17],z)
    pos=lambda x:np.maximum(0,x)
    F['rad']=pos(-F['skin'])*pos(-F['dt6'])/(1+F['ws'])
    F['basin']=pos(F['enc_mean'])*pos(F['inv'])/(1+F['ws'])
    F['marine']=F['sea10']*pos(F['sstd'])*np.exp(-pos(F['dpd'])/3)
    F['contact']=F['cc']*np.exp(-pos(F['cbz'])*5)
    F['upslope']=pos(F['lift'])*np.clip((F['rh']-75)/20,0,1)
    q=pd.DataFrame({k:np.broadcast_to(F[k],F['u'].shape).astype('f').ravel() for k in dict.fromkeys(low+high)})
    q['s']=np.tile(g.s,len(X['t']))
    q['t']=np.repeat(X['t'].astype('datetime64[ns]'),len(g))
    frames.append(q)
A=pd.concat(frames,ignore_index=True).merge(D,on=['s','t'],validate='1:1').merge(g[['s','lat','lon','e','name']],on='s')
assert len(A)==len(D)
del frames,D
S=A.drop_duplicates('s')[['s','b','hold','lat','lon','e','name']].copy()
S['ky']=S.lat.between(30,33.99)&S.lon.between(128,132.1)&~((S.lat>=33.85)&(S.lon>=131))
kb=set(S.loc[S.ky,'b'])
print('DATA',len(A),len(S),S.ky.sum(),flush=True)
print(S[S.e.between(400,800)|S.ky][['name','e','hold','ky']].to_string(index=False))
x=np.clip((A.e-400)/400,0,1)
w=x*x*(3-2*x)
# Keep all Kyushu blocks together. Other development blocks in five disjoint folds.
rest=sorted(set(S.loc[~S.hold,'b'])-kb)
fold={b:i%5 for i,b in enumerate(np.random.default_rng(39).permutation(rest))}
A['fold']=A.b.map(fold).fillna(-1).astype(int)
for num in [-1,0,1,2,3,4]:
    test=(A.fold==num)&(~A.hold if num>=0 else True)
    train=~A.hold & ~A.b.isin(A.loc[test,'b'])
    assert not set(A.loc[train,'b'])&set(A.loc[test,'b'])
    for key,cols in [('low',low),('high',high)]:
        fit=HistGradientBoostingClassifier(max_iter=55,max_leaf_nodes=15,min_samples_leaf=120,learning_rate=.1,l2_regularization=2,early_stopping=False,random_state=39)
        fit.fit(A.loc[train,cols],A.loc[train,'fog'])
        A.loc[test,key]=fit.predict_proba(A.loc[test,cols])[:,1]
    print('DATA fold',num,train.sum(),test.sum(),flush=True)
A['step']=np.where(A.e<600,A.low,A.high)
A['blend']=(1-w)*A.low+w*A.high
models=['step','blend','low','high']
assert np.isfinite(A[models]).all().all()
assert np.allclose(A.step[~x.between(.0000000001,.9999999999)],A.blend[~x.between(.0000000001,.9999999999)])
cols=['fog']+models
S=S.merge(A.groupby('s')[cols].mean().reset_index(),on='s')
old=pd.read_csv('blend39/stations.csv',dtype={'s':str}).set_index('s')
S['s']=S.s.astype(str)
assert np.allclose(S[cols],old.loc[S.s,cols],atol=1e-8)
S['ky']=S.ky & (S.name!='SHIMONOSEKI')
# Study target is the equal-station regional mean. Scale long-term frequencies only.
def allocate(d):
    target=d.low.sum()
    base=d.blend*(target/d.blend.sum())
    mountain=d.high*(target/d.high.sum())
    ranked=base.copy()
    for _,group in d.groupby(d.e//50):
        ix=group.sort_values(['high','s']).index
        ranked.loc[ix]=np.sort(base.loc[ix])
    return pd.DataFrame(dict(anchor=base,half=(base+mountain)/2,mountain=mountain,ranked=ranked))
extra=['anchor','half','mountain','ranked']
models=['blend']+extra
S=S.join(pd.concat([allocate(d) for _,d in S.groupby('b')]))
drift=S.groupby('b')[extra].mean().sub(S.groupby('b').low.mean(),axis=0).abs().max().max()
assert drift<1e-10 and S[extra].min().min()>=0 and S[extra].max().max()<=1
print('DATA mean drift',drift)
S.to_csv(out/'stations.csv',index=False)
# For common observation times use the frozen regional coefficients on the
# period means. Reorder the two anchor values by mountain score for ranked.
series={str(k):d.set_index('t')[cols] for k,d in A.groupby('s')}
pairs=[]
for block,d in S.groupby('b'):
    rb=d.low.sum()/d.blend.sum()
    rh=d.low.sum()/d.high.sum()
    for i,j in combinations(d.itertuples(),2):
        if i.e//50!=j.e//50:continue
        u,v=series[i.s].align(series[j.s],join='inner')
        if len(u)<500:continue
        delta=(u-v).mean()
        if abs(delta.fog)<1e-10:continue
        B,H=delta.blend*rb,delta.high*rh
        diffs=[delta.blend,B,(B+H)/2,H,np.sign(H)*abs(B)]
        hit=lambda x:.5 if abs(x)<1e-10 else float(x*delta.fog>0)
        pairs.append([block,i.s,j.s,len(u),abs(i.e-j.e),*[hit(x) for x in diffs],*[hit(getattr(i,m)-getattr(j,m)) for m in models]])
P=pd.DataFrame(pairs,columns=['b','i','j','n','dz']+models+['static_'+m for m in models])
oldp=pd.read_csv('blend39/pairs.csv',dtype={'i':str,'j':str})
assert len(P)==len(oldp)==262
assert P.set_index(['i','j']).blend.sort_index().equals(oldp.set_index(['i','j']).blend.sort_index()) or np.allclose(P.set_index(['i','j']).blend.sort_index(),oldp.set_index(['i','j']).blend.sort_index())
P.to_csv(out/'pairs.csv',index=False)
rows=[]
for region,sel in [('kyushu',S.ky),('kyushu_held',S.ky&S.hold),('held',S.hold),('outside',~S.ky),('all',S.e.notna())]:
    for band,mask in [('all',S.e.notna()),('below600',S.e<600),('transition',(S.e>400)&(S.e<800)),('above600',S.e>=600)]:
        d=S[sel&mask]
        p=P[P.i.isin(d.s)&P.j.isin(d.s)]
        for m in models:
            rows.append([region,band,m,len(d),d.b.nunique(),100*abs(d[m]-d.fog).mean(),len(p),p.b.nunique(),100*p[m].mean(),(p.dz<=10).sum(),100*p.loc[p.dz<=10,m].mean(),100*p['static_'+m].mean()])
R=pd.DataFrame(rows,columns='region band model n blocks mae_pp pairs pair_blocks rank_pct strict_n strict_pct static_pct'.split())
R.to_csv(out/'scores.csv',index=False)
print(R[R.band=='below600'].to_string(index=False))
