"""Replay fixed RF7 on intact inputs. No holdout reporting unless G1-G3 pass."""
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score
import realfog7 as r
import realfog_fit2 as old
from realfog6 import ramp,si,lo

out=Path('report')
out.mkdir(exist_ok=True)
assert old.STAGE3
obs=sorted(Path('o7').rglob('obs_*.pkl'))
cols=sorted(Path('e7').rglob('st_*.npz'))
assert [p.name for p in sorted(obs,key=lambda p:p.name)]==[f'obs_{k}.pkl' for k in range(6)]
assert sorted(p.name for p in cols)==[f'st_{k:02d}.npz' for k in range(14)]
tm=np.concatenate([np.load(p)['t'] for p in cols])
assert len(np.unique(tm))==len(tm) and set(pd.to_datetime(tm))<=set(r.times())
print('weather',len(tm),'of',len(r.times()))
assert len(tm)>=.99*len(r.times())
o=pd.concat([pd.read_pickle(p) for p in obs])
assert not o.duplicated(['s','t']).any()
print('observations',len(o),'stations',o.s.nunique(),'snow',o.snow.sum())
quality=dict(weather=len(tm),planned=len(r.times()),records=len(o),stations=o.s.nunique(),snow=o.snow.sum())
del o
D,g=r.table()
print('before complete case',D.shape,D.s.nunique(),D[r.cols()].isna().sum().to_dict())
D=D[D[r.cols()].notna().all(axis=1)].reset_index(drop=True)
assert np.isfinite(D[r.cols()].values).all() and not D.duplicated(['s','t']).any()
D['v11']=si(lo(old.ens(joblib.load('frozen/models.joblib'),D))+ramp(D.elev.to_numpy(float)*1000,'c'))
st=D.drop_duplicates('s')[['s','lat','lon']].copy()
st['b']=(st.lat*111.2//100).astype(int)*1000+(st.lon*91//100).astype(int)
B=np.sort(st.b.unique())
rng=np.random.default_rng(2026)
hold=set(rng.choice(B,round(.2*len(B)),replace=False))
rest=rng.permutation([b for b in B if b not in hold])
fold={b:k%5 for k,b in enumerate(rest)}
D['b']=D.s.map(st.set_index('s').b)
H=D.b.isin(hold).to_numpy()
f=D.b.map(fold).to_numpy()
D['p']=np.nan
D['null']=np.nan
quality.update(rows=len(D),eligible=D.s.nunique(),blocks=len(B),reserved=len(hold),reserved_sites=D[H].s.nunique())
print(quality)
def apply(tr,te):
    assert not set(D.b[tr]) & set(D.b[te])
    train=D[tr]
    M=r.train(train)
    D.loc[te,'p']=r.prob(M,D[te])
    D.loc[te,'null']=r.shares(train,['fog']).fog.median()
for k in range(5):
    te=(f==k)&~H
    apply(~H & ~te,te)
    print('fold',k,'stations',D[te].s.nunique())
assert D.p[H].isna().all() and D.p[~H].notna().all()
rows=[]
def calc(x):
    return np.array([abs(x.p-x.fog).mean(),abs(x.v11-x.fog).mean(),
                     spearmanr(x.fog,x.p)[0],spearmanr(x.fog,x.v11)[0]])
def evaluate(E,stage):
    S=r.shares(E,['fog','p','v11','null']).merge(E[['s','b','coast']].drop_duplicates(),on='s',validate='1:1')
    S['coast']=np.expm1(S.coast)
    auc={s:(roc_auc_score(x.fog,x.p),roc_auc_score(x.fog,x.v11)) for s,x in E.groupby('s') if x.fog.sum()>=10 and x.fog.nunique()==2}
    low=S.e<600
    coast=S.coast<=5
    basin=S.pos<.35
    table={}
    for name,mask in [('all',S.e.notna()),('below600',low),('below200',S.e<200),('200to600',low&(S.e>=200)),
                      ('G2',(low&(S.e>=200))|(~low&basin)),('coastal',low&coast),
                      ('inland_basin',low&~coast&basin),('inland_other',low&~coast&~basin)]:
        x=S[mask]
        if len(x)<3:continue
        m,m0,rho,rho0=calc(x)
        a=np.array([auc[s] for s in x.s if s in auc]).reshape(-1,2)
        v=dict(stage=stage,group=name,n=len(x),blocks=x.b.nunique(),obs=x.fog.mean(),pred=x.p.mean(),v11=x.v11.mean(),
               mae=m,mae11=m0,median_mae=abs(x.fog-x.null).mean(),rho=rho,rho11=rho0,r=x.fog.corr(x.p),
               auc_n=len(a),auc=a[:,0].mean(),auc11=a[:,1].mean())
        if name in ['below600','below200','200to600','coastal','inland_basin','inland_other'] and x.b.nunique()>=5:
            groups=list(x.groupby('b').indices.values())
            boot=np.random.default_rng(731)
            a0=x[['fog','p','v11']].to_numpy()
            from scipy.stats import rankdata
            changes=[]
            for _ in range(3000):
                ix=np.concatenate([groups[i] for i in boot.integers(len(groups),size=len(groups))])
                y,p,q=a0[ix].T
                if np.ptp(y)==0:continue
                mat=np.corrcoef(rankdata(a0[ix],axis=0).T)
                changes.append([np.mean(abs(y-q)-abs(y-p)),mat[0,1]-mat[0,2]])
            if changes:
                (v['gain_lo'],v['rho_gain_lo']),(v['gain_hi'],v['rho_gain_hi'])=np.nanquantile(changes,[.025,.975],axis=0)
        table[name]=v
        rows.append(v)
        print(stage,name,len(x),m,m0,rho,rho0)
    return table,S
t,S=evaluate(D[~H],'cv')
a,b,c=t['below200'],t['G2'],t['all']
# Original RF7 comparison to the development-set median. Also report a training-fold-only median.
x=S[S.e<200]
orig=abs(x.fog-S.fog.median()).mean()
g1=a['r']>=.6 and a['rho']>=.6 and a['mae']<=.75*orig
g2=b['rho']>=.5 and b['mae']<b['mae11']
g3=c['auc']>c['auc11']
quality.update(G1=g1,G2=g2,G3=g3,original_null=orig)
if g1 and g2 and g3:
    apply(~H,H)
    held,_=evaluate(D[H],'held')
    h=held['all']
    quality['pass_hold']=h['r']>=.5 and h['mae']<h['median_mae']
else:
    assert D.p[H].isna().all()
    quality['pass_hold']='not_opened'
pd.DataFrame(rows).to_csv(out/'scores.csv',index=False)
pd.DataFrame([quality]).to_csv(out/'audit.csv',index=False)
print(quality)
