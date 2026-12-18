import pandas as pd,numpy as np
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import roc_auc_score,average_precision_score
from scipy.stats import spearmanr
def distance(a):
 lat,lon=np.deg2rad(a.lat.to_numpy()),np.deg2rad(a.lon.to_numpy())
 return 12742*np.arcsin(np.sqrt(np.sin((lat[:,None]-lat)/2)**2+np.cos(lat[:,None])*np.cos(lat)*np.sin((lon[:,None]-lon)/2)**2))
def geom(a):
 groups,g=np.unique(a.STATION,return_inverse=True)
 ss=a.drop_duplicates('STATION').set_index('STATION').loc[groups]
 reg=ss.region.values;z=ss.z.values
 H=(reg[:,None]==reg)
 P=H&(distance(ss)<=150)&(np.abs(z[:,None]-z)<=100)
 return g,ss,H,np.where(np.triu(P,1))
common=[];scores=[];pairs=[];diff=[]
def err(a,m):
 e=(a[m]-a.fog)*100
 return np.abs(e).mean(),np.sqrt(((e-e.groupby(a.region).transform('mean'))**2).mean())
for run in ['main10','all10','main5','main20','main50']:
 df=pd.read_csv('offset_'+run+'.csv.gz',dtype={'STATION':str})
 for year,d in df.groupby('year'):
    base=dict(run=run,year=year)
    d=d.copy()
    d['constant']=d.region.map({r:df.loc[(df.year!=year)&(df.region!=r),'fog'].mean() for r in d.region.unique()})
    models=[m for m in ['raw','cal','net','no_layer','no_flow','constant'] if m in d]
    a=d.groupby(['STATION','region','lat','lon','z'],as_index=False)[['fog']+models].mean()
    assert a.STATION.is_unique
    for m,label in [('net','locked'),('cal','locked_cal')]:
        for _,u in a.groupby('region'):
            p=IsotonicRegression().fit_transform(u.raw,u[m])
            a.loc[u.index,label]=.999*p+.001*u.raw
            assert ((np.diff(u.raw.sort_values())>0)==(np.diff(a.loc[u.raw.sort_values().index,label])>0)).all()
    _,ss,_,(i,j)=geom(a)
    if run=='main10':
        tables={k:g.set_index('slot')[['fog']+models] for k,g in d.groupby('STATION')}
        for l,h in zip(i,j):
            u,v=tables[ss.index[l]],tables[ss.index[h]]
            t=u.index.intersection(v.index)
            assert len(t)
            delta=u.loc[t].sum()-v.loc[t].sum()
            common.append(dict(**base,region=ss.region.iloc[l],a=ss.index[l],b=ss.index[h],shared=len(t),fog_difference=int(delta.fog),
                **{m:((1+np.sign(delta[m])*np.sign(delta.fog))/2 if delta.fog else np.nan) for m in models}))
    sign=lambda m:np.sign(ss[m].values[i]-ss[m].values[j])
    ok=sign('fog')!=0
    point=lambda m:((1+sign('fog')*sign(m))/2)[ok]
    for m in models+['locked','locked_cal']:
        mae,rmse=err(a,m)
        h={}
        if m in models:
            h=dict(brier=((d[m]-d.fog)**2).mean(),auc=roc_auc_score(d.fog,d[m]),AP=average_precision_score(d.fog,d[m]))
        scores.append(dict(**base,model=m,sites=len(a),n=len(d),events=int(d.fog.sum()),obs_pct=a.fog.mean()*100,pred_pct=a[m].mean()*100,mae=mae,within_rmse=rmse,rho=spearmanr(a.fog,a[m])[0],**h))
        for ref in ['raw','cal']:
            x=point(m);y=point(ref)
            pairs.append(dict(**base,model=m,ref=ref,eligible=len(i),non_tie=len(x),credit=x.sum(),gain=(x>y).sum(),loss=(x<y).sum()))
    for m,r in [('cal','raw'),('net','cal'),('locked','locked_cal'),('locked','raw'),('net','no_flow'),('net','no_layer')]:
        if r not in a:continue
        for reg in sorted(a.region.unique()):
            for scope,b in [('only',a[a.region==reg]),('omit',a[a.region!=reg])]:
                v,w=np.subtract(err(b,m),err(b,r))
                diff.append(dict(**base,model=m,ref=r,scope=scope,region=reg,n=len(b),delta_mae=v,delta_within_rmse=w))
for n,data in [('common',common),('scores',scores),('pairs',pairs),('diff',diff)]:
 pd.DataFrame(data).to_csv('offset_'+n+'.csv',index=False,float_format='%.7f')
