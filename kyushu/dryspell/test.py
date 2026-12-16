"""Run from kyushu after events.py. Per-year exposure, then mean across dry Augusts."""
import sys
import pandas as pd,numpy as np
from sklearn.metrics import roc_auc_score
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
s=pd.read_csv('shared/local.csv.gz')
d=pd.read_csv('points.csv.gz').query("region=='Kyushu' and quality!='coarse'")
sp=['Lepisorus microphyllus','Dryopteris maximowicziana']
q=d[(d.target==0)&d.species.notna()&~d.species.isin(sp)].copy()
q['major']=q.datasetKey.str.startswith('848f7570')
q['early']=q.year<=2010
fam=d[(d.target==1)&~d.species.isin(['Vandenboschia quelpaertensis','Vandenboschia stenosiphon'])]
targets={'family':fam,'minus_Hb':fam[fam.species!='Hymenophyllum barbatum'],**{k:d[d.species==k] for k in sp}}
controls='x y z vpd vmax ppt pmaxv north east slope valley7 valley23 valley69 obstruction'.split()
q=q.merge(s[controls].assign(site=np.arange(len(s))).drop(columns='z'),on=['x','y'],validate='many_to_one',how='left')
assert q.site.notna().all()
def background(a):
    return a.groupby('unit').agg(dict(key='size',species='nunique',datasetKey='nunique',year='nunique',**{k:'mean' for k in controls+['major','early']}))
grid=background(q)
assert len(grid)==3799
summary=[];results=[];means=[]
years=sys.argv[1:] or ['2001','2013','2016','2020']
raw={y:pd.read_csv(f'dryspell/local_{y}.csv.gz') for y in years}
if set(raw)>={'2001','2013','2016'}:
    raw['August']=sum(raw[y] for y in ['2001','2013','2016'])/3
def aggregate(data,keep):
    B=data.iloc[q.site].reset_index(drop=True).assign(unit=q.unit.values)
    return B[keep].groupby('unit').mean()
def design(b):
    return np.c_[b.x,b.y,b.z,b.z**2,np.log1p(b[['key','species','datasetKey','year']]),b.major,b.early,b.vpd,b.vmax,
                 np.log(b.ppt),np.log(b.pmaxv),b[['north','east','slope','valley7','valley23','valley69','obstruction','sub','actual','cloud']]]
def score(b,y,panel,method,tag,width,name):
    groups=(np.floor(b.x/width)*1000+np.floor(b.y/width)).to_numpy()
    baseline=design(b)
    idx=['hours','sustained','peak']
    obs=b[[k+tag for k in idx]].values
    delta=b[[method+'_'+k+tag for k in idx]].values
    base=np.c_[baseline,obs]
    diff=b['delta' if method=='mean' else 'near_delta'].values
    models={'base':base,'duration':np.c_[base,delta[:,1]],'longest':np.c_[base,delta[:,2]],
            'total':np.c_[base,delta[:,0]],'vpd_difference':np.c_[base,diff]}
    if name=='family' and method=='mean' and tag=='05' and width==.5:
        models['environment']=baseline
    L={};au={};co={}
    for k,A in models.items():
        pred=np.zeros(len(y));coef=[]
        for g in np.unique(groups):
            tr=groups!=g
            X=StandardScaler().fit(A[tr]).transform(A)
            lr=LogisticRegression(C=.1,solver='newton-cholesky',tol=1e-7).fit(X[tr],y[tr])
            pred[~tr]=lr.predict_proba(X[~tr])[:,1]
            coef.append(lr.coef_[0,-1])
        L[k]=-np.log(np.where(y,pred,1-pred))
        au[k]=roc_auc_score(y,pred)
        co[k]=np.mean(coef)
    for k in models:
        if k=='base':continue
        ref,plus=('environment','base') if k=='environment' else ('base',k)
        sums=pd.DataFrame(np.c_[L[ref],L[plus]]).groupby(groups).sum().values
        gain=lambda t:100*(1-t[...,1]/t[...,0])
        boot=np.random.default_rng(123).choice(sums,(4999,len(sums)),axis=0).sum(1)
        results.append([panel,name,method,int(tag)/10,width,len(y),sum(y),len(sums),ref,plus,au[ref],au[plus],gain(sums.sum(0)),*np.quantile(gain(boot),[.025,.975]),co[plus] if ref=='base' else np.nan])
for panel,data in raw.items():
    assert len(data)==len(s)
    data=data.rename(columns={'vpd':'actual'})
    for scope in ['all','above']:
        keep=np.ones(len(q),bool) if scope=='all' else (data['sub'].values[q.site]==0)
        B=aggregate(data,keep)
        b=background(q[keep]).join(B)
        for method in ['mean','near']:
            for tag in ['05','10','15']:
                cols=[method+'_'+k+tag for k in ['hours','sustained','peak']]
                summary.append([panel,scope,method,int(tag)/10,len(b),b.actual.mean(),b.cloud.mean(),b.supported.mean(),
                    b['delta' if method=='mean' else 'near_delta'].mean(),*b[['hours'+tag,'sustained'+tag,'peak'+tag]].mean(),
                    *b[cols].mean(),*(b[cols]>0).mean(),*(b[cols]<0).mean()])
        if scope=='above' and panel!='August':continue
        for name,t in targets.items():
            y=b.index.isin(t.unit).astype(int)
            for flag in [0,1]:
                part=b[y==flag]
                means.append([panel,scope,name,flag,len(part),*part[['z','actual','cloud','delta','hours05','sustained05','peak05','mean_hours05','mean_sustained05','mean_peak05']].mean()])
            if name!='family' and (panel!='August' or scope!='all'):continue
            choices=[('mean','05',.5)]
            if name=='family' and scope=='all':
                choices.append(('near','05',.5))
            if panel=='August' and name=='family' and scope=='all':
                choices+=[('mean','10',.5),('mean','15',.5),('mean','05',.25),('mean','05',1.)]
            for method,tag,width in choices:
                score(b,y,panel if scope=='all' else 'August_above',method,tag,width,name)
    print(panel,flush=True)
for name,rows,fields in [('exposure',summary,'panel scope method cutoff n vpd cloud supported delta hours sustained peak diff_hours diff_sustained diff_peak pos_hours pos_sustained pos_peak neg_hours neg_sustained neg_peak'),
 ('models',results,'panel target method cutoff width n cases blocks reference model auc0 auc1 gain lo hi beta'),
 ('means',means,'panel scope target recorded n z vpd cloud delta hours sustained peak diff_hours diff_sustained diff_peak')]:
    pd.DataFrame(rows,columns=fields.split()).to_csv('dryspell/'+name+'.csv',index=False)
