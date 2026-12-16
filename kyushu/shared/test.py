"""Spatial log-loss comparisons on a common non-focal sampling frame."""
import pandas as pd,numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
d=pd.read_csv('points.csv.gz').query("region=='Kyushu' and quality!='coarse'")
s=pd.read_csv('shared/local.csv.gz')
d=d.merge(s.drop(columns=['z','region']),on=['x','y'],how='left',validate='many_to_one')
assert d.actual.notna().all()
sp=['Lepisorus microphyllus','Dryopteris maximowicziana']
q=d[(d.target==0)&d.species.notna()&~d.species.isin(sp)].copy()
q['major']=q.datasetKey.str.startswith('848f7570')
q['early']=q.year<=2010
fam=d[(d.target==1)&~d.species.isin(['Vandenboschia quelpaertensis','Vandenboschia stenosiphon'])]
targets={'family':fam,'minus_Hb':fam[fam.species!='Hymenophyllum barbatum'],**{k:d[d.species==k] for k in sp}}
cols=[k for k in s if k!='region']+['major','early']
def grids(a):
    return a.groupby('unit').agg(dict(key='size',species='nunique',datasetKey='nunique',year='nunique',**{k:'mean' for k in cols}))
b0=grids(q)
mount=pd.read_csv('season/env.csv.gz').query("region=='Kyushu' and species not in @sp")
m=grids(q[q.key.isin(mount.key)]).join(mount.groupby('unit')[['annual','mpeak']].mean())
rows=[];des=[]
def evaluate(label,b,width,mode):
    G=(np.floor(b.x/width)*1000+np.floor(b.y/width)).to_numpy()
    z=np.c_[b.x,b.y,b.z,b.z**2,np.log1p(b[['key','species','datasetKey','year']]),b.major,b.early,b.vpd,b.vmax,np.log(b.ppt),np.log(b.pmaxv)]
    terrain=b[['north','east','slope','valley7','valley23','valley69','obstruction']].values
    weather=b[['sub','actual','rain_mm','rain_gap']].values
    dry=b[['dry_hours','dry_peak','onsets']].values
    water=b[['wet_hours','hit','gain']].values
    Z=np.c_[z,terrain];W=np.c_[Z,weather]
    if mode=='main':
        designs={'base':z,'terrain':Z,'weather':W,'dry':np.c_[W,dry],'water':np.c_[W,water],
                 'delta':np.c_[W,b.delta_main],'strict':np.c_[W,b.delta_strict],'loose':np.c_[W,b.delta_loose],
                 'cloud':np.c_[W,b.cloud],'both':np.c_[W,b.cloud,b.delta_main]}
        pairs=[('base','terrain'),('weather','dry'),('weather','water'),('weather','delta'),('weather','strict'),('weather','loose'),('weather','cloud'),('cloud','both')]
        if label=='mountain':
            designs['MCI']=np.c_[Z,b.annual,b.mpeak];pairs.append(('terrain','MCI'))
        if label=='main':
            for k in ['slope','obstruction','valley7','valley23','valley69','dry_peak','gain','hit']:
                designs[k]=np.c_[z,b[k]] if k in ['slope','obstruction','valley7','valley23','valley69'] else np.c_[W,b[k]]
                pairs.append(('base' if designs[k].shape[1]==z.shape[1]+1 else 'weather',k))
    elif mode=='match':
        designs={'weather':W}
        pairs=[]
        for h in ['1','6']:
            designs['h'+h]=np.c_[W,b['h'+h]]
            designs['d'+h]=np.c_[W,b['h'+h],b['d'+h]]
            pairs.extend([('weather','h'+h),('h'+h,'d'+h)])
    else:
        L,K=[b.index.isin(targets[key].unit).astype(int) for key in sp]
        designs={'base':z,'terrain':Z,'complete':np.c_[W,dry,water,b.cloud,b.delta_main]}
        if label=='mountain':
            designs['complete']=np.c_[designs['complete'],b.annual,b.mpeak]
        pairs=[]
        for ref,A in list(designs.items()):
            for key,col in [('L',L),('K',K),('LK',np.c_[L,K])]:
                designs[ref+key]=np.c_[A,col]
                pairs.append((ref,ref+key))
    for name,t in targets.items():
        if mode=='association' and name in sp:continue
        if label=='major':t=t[t.datasetKey.str.startswith('848f7570')]
        y=b.index.isin(t.unit).astype(int)
        for flag in [0,1]:
            a=b[y==flag]
            des.append([label,name,flag,len(a),*a[['z','actual','scenario_vpd','cloud','support_main','delta_main','valley23','obstruction','slope']].mean()])
        ll={};auc={};coef={}
        for key,X in designs.items():
            p=np.zeros(len(b));co=[]
            for g in np.unique(G):
                tr=G!=g
                A=StandardScaler().fit(X[tr]).transform(X)
                lr=LogisticRegression(C=.1,solver='newton-cholesky',tol=1e-7).fit(A[tr],y[tr])
                p[~tr]=lr.predict_proba(A[~tr])[:,1]
                co.append(lr.coef_[0,-1])
            ll[key]=-np.log(np.where(y,p,1-p))
            auc[key]=roc_auc_score(y,p)
            coef[key]=np.mean(co)
        for base,plus in pairs:
            sums=pd.DataFrame({0:ll[base],1:ll[plus]}).groupby(G).sum().values
            gain=lambda a:100*(1-a[...,1]/a[...,0])
            boot=np.random.default_rng(48).choice(sums,(4999,len(sums)),axis=0).sum(1)
            rows.append([label,name,len(b),sum(y),len(sums),base,plus,auc[base],auc[plus],gain(sums.sum(0)),*np.quantile(gain(boot),[.025,.975]),coef[plus] if designs[plus].shape[1]==designs[base].shape[1]+1 else np.nan])
for label,b,width in [('main',b0,.5),('fine',b0,.25),('coarse',b0,1),('mountain',m,.5),('above',grids(q[q['sub']==0]),.5),('major',grids(q[q.major]),.5)]:
    evaluate(label,b,width,'main')
r=pd.DataFrame(rows,columns='scenario target n cases blocks base plus auc0 auc1 gain lo hi beta'.split())
r.to_csv('shared/results.csv',index=False)
pd.DataFrame(des,columns='scenario target recorded n z actual scenario_vpd cloud support delta valley23 obstruction slope'.split()).to_csv('shared/means.csv',index=False)
rows.clear()
for label,b in [('main',b0),('mountain',m)]:
    evaluate(label,b,.5,'association')
r=pd.DataFrame(rows,columns='scenario target n cases blocks base plus auc0 auc1 gain lo hi beta'.split())
r.to_csv('shared/association.csv',index=False)
rows.clear()
match=pd.read_csv('shared/matched.csv.gz')
extra=q.merge(match,on=['x','y'],validate='many_to_one').groupby('unit')[['d1','d6','h1','h6','eligible1','eligible6']].mean()
b0=b0.join(extra)
assert b0.d1.notna().all()
b0[['actual','scenario_vpd','cloud','support_main','delta_main','delta_strict','delta_loose','d1','d6','h1','h6','eligible1','eligible6']].mean().rename('mean').to_csv('shared/support.csv')
evaluate('main',b0,.5,'match')
r=pd.DataFrame(rows,columns='scenario target n cases blocks base plus auc0 auc1 gain lo hi beta'.split())
r.to_csv('shared/matched_results.csv',index=False)
