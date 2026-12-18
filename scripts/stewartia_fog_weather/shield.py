import numpy as np,pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score,average_precision_score
from sklearn.preprocessing import StandardScaler
from scipy.special import ndtr
from scipy.stats import spearmanr
df=pd.read_csv('ir_oof.csv.gz',dtype={'STATION':str})
cl=pd.read_csv('clwc/panel.csv',dtype={'STATION':str})
keys=['STATION','slot']
df=df.merge(cl[keys+['R0','rhgrad','liq','liqgrad','fog']].rename(columns={'fog':'check'}),how='left',on=keys,validate='m:1')
assert len(df)==9390+9537
assert (df.fog[df.check.notna()]==df.check.dropna()).all()
assert (df.query("run=='main'").check.notna()==df.query("run=='main'").cls10.eq('contact')).all()
def features(a,threshold):
    z=a.z
    depth=(a.top10-a.base10)
    touch=(ndtr((z-a.base10)/300)*ndtr((a.top10-z)/300)).fillna(0)
    near=1/(1+((a.base10-z).clip(lower=0).fillna(1e5)/500)**2+((z-a.top10).clip(lower=0).fillna(1e5)/500)**2)
    gate=a.cth.notna()&a.top10.notna()&(a.top10<6000)
    shield=gate&(a.cth-a.top10>=threshold)
    inv=(a.inv>=1)
    below=inv&(a.invz>a.dz)
    above=inv&~below
    base=np.c_[np.sqrt(a.raw),touch,np.log1p(depth.fillna(0)),a.rh,a.lcl.clip(0,3000),a.nd2,a.night,a.speed,a.slope*a.speed,a.v3,a.relief,a.sin,a.cos]
    blocks={'flags':np.c_[gate,gate*touch],'shield':np.c_[shield,shield*touch,shield*near],
            'inv':np.c_[below,above,below*touch,above*touch,a.inv.clip(0,8)],
            'rh':np.c_[(a.R0-1).fillna(0),a.rhgrad.fillna(0)],
            'water':np.c_[a.liq.fillna(0),a.liqgrad.fillna(0)]}
    return base,blocks
metrics=[];hours=[];sites=[];strata=[]
def run(a,yr,limit,scope):
    a=a.reset_index(drop=True)
    base,blocks=features(a,limit)
    cases={'base':[],'flags':['flags'],'shield':['flags','shield'],'inv':['inv'],'control':['inv','flags'],'joint':['inv','flags','shield']}
    if scope=='main' and limit==1500:
        cases['humidity']=cases['joint']+['rh']
        cases['liquid']=cases['humidity']+['water']
    if limit!=1500:cases={'joint':cases['joint']}
    y=a.fog.values
    test=a.year.eq(yr)
    a['ratio']=np.nan
    for r in sorted(a.region.unique()):
        tr=(~test)&a.region.ne(r);te=test&a.region.eq(r)
        assert not set(a.STATION[tr])&set(a.STATION[te])
        u=a[tr].groupby('STATION')[['fog','raw']].mean()
        a.loc[te,'ratio']=u.fog.mean()/u.raw.mean()
        for m,v in cases.items():
            x=np.column_stack([base]+[blocks[k] for k in v])
            std=StandardScaler().fit(x[tr])
            X=std.transform(x).clip(-5,5)
            model=LogisticRegression(C=.1,max_iter=1000).fit(X[tr],y[tr])
            a.loc[te,m]=model.predict_proba(X[te])[:,1]
    b=a[test].copy()
    g=b.groupby(['region','STATION'])[['fog','raw','ratio']+list(cases)].mean()
    avg=lambda u:u.groupby(level=0).transform('mean')
    if limit==1500:
        g['scaled']=g.raw*g.ratio
        g['constant']=avg(g.raw)*g.ratio
    for m in cases:
        g[m+'_lock']=g.raw*avg(g[m])/avg(g.raw)
        assert (g[m+'_lock'].between(0,1)).all()
        assert np.allclose(avg(g[m]),avg(g[m+'_lock']))
        assert g.groupby(level=0)[m+'_lock'].rank().equals(g.groupby(level=0).raw.rank())
    meta=[scope,yr,limit]
    for m in g.columns.drop(['fog','ratio']):
        if limit!=1500 and m=='raw':continue
        for region,q in [('all',g),*g.groupby(level=0)]:
            e=100*(q[m]-q.fog)
            metrics.append(meta+[region,m,len(q),e.abs().mean(),abs(e.groupby(level=0).mean()).mean(),np.sqrt(((e-avg(e))**2).mean()),spearmanr(q[m]-avg(q[m]),q.fog-avg(q.fog)).statistic if m!='constant' else np.nan])
        if m in b:
            hours.append(meta+[m,len(b),int(b.fog.sum()),roc_auc_score(b.fog,b[m]),average_precision_score(b.fog,b[m]),np.mean((b[m]-b.fog)**2)])
    if limit==1500:
        sites.append(g.reset_index().assign(scope=scope,year=yr))
        if scope=='main':
            for sub,c in [('eligible',b[b.top10.lt(6000)&b.cth.notna()]),('contact',b[b.cls10=='contact'])]:
                for group,u in c.groupby(np.select([c.cth.isna()|c.top10.ge(6000),c.cth-c.top10>=limit],['unknown','high'],default='other')):
                    strata.append([yr,sub,group,len(u),int(u.fog.sum()),u.fog.mean()]+[((u[k]-u.fog)**2).mean() for k in ['control','joint','humidity','liquid']])
for scope,a in df.groupby('run'):
 for yr in [2024,2023]:
    for threshold in [1500,750,3000]:run(a,yr,threshold,scope)
def save(name,x,cols):
 pd.DataFrame(x,columns=cols.split()).to_csv('shield_'+name+'.csv',index=False,float_format='%.8f')
save('scores',metrics,'scope year threshold region model sites MAE regionMAE withinRMSE rho')
save('hours',hours,'scope year threshold model n fog AUC AP Brier')
save('strata',strata,'year subset status n fog rate control joint humidity liquid')
pd.concat(sites).to_csv('shield_sites_local.csv',index=False)
