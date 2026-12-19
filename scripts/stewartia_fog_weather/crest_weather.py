import pandas as pd,numpy as np
from scipy.stats import spearmanr,rankdata
from scipy.spatial.distance import cdist
x=pd.read_csv('crest_flow_local.csv.gz',dtype={'id':str},parse_dates=['slot'])
def stats(b):
    sec=np.floor(((b.bearing+22.5)%360)/45).astype(int)
    top=int(np.bincount(sec,minlength=8).argmax())
    near=(b.gap.abs()<=300)
    return dict(dirE=b.east.mean(),dirN=b.north.mean(),modal=45*top,modal_share=(sec==top).mean(),
        exposure=b.exposure.mean(),flux=b.supply.mean(),lift=b.moist_lift.mean(),local=b.local_flux.mean(),
        inversion=b.gap.notna().mean(),gap_km=b.gap.fillna(0).clip(-1500,1500).mean()/1000,
        near=near.mean(),mean_gap=b.gap.mean(),n=len(b))
a=pd.read_csv('crest_sites.csv',dtype={'id':str}).query('valid').copy()
a['tpi1']=a.z-a.avg1
for name in ['future','dry']:
    a=a.merge(pd.read_csv('crest_'+name+'.csv')[['id',name]],how='left',on='id',validate='1:1')
T=['z','tpi','tpi1','relief']
W=['dirE','dirN','exposure']
S=['flux','lift']
I=['inversion','gap_km','near']
M={'terrain':T,'wind':T+W,'supply':T+S,'inversion':T+I,'full':T+W+S+I,
   'noWind':T+S+I,'noSupply':T+W+I,'noInversion':T+W+S,'local':T+W+['local']+I,
   'geo':T+['lat','lon'],'geoFull':T+['lat','lon']+W+S+I,'mci':T+['raw'],'mciFull':T+['raw']+W+S+I}
def model(X,y,train,test,alpha):
    tr=X[train];v=y[train];mu=tr.mean(0);sd=tr.std(0).clip(1e-9)
    z=(tr-mu)/sd
    coef=np.linalg.solve(z.T@z+alpha*np.eye(z.shape[1]),z.T@(v-v.mean()))
    return np.clip(v.mean()+(X[test]-mu)/sd@coef,0,1)
scores=[];preds=[];pairs=[];features=[]
def run(d,km,design,alpha,methods):
    d=d.reset_index(drop=True)
    summit=d.type.eq('summit').values
    test=np.flatnonzero(summit)
    trainable=np.ones(len(d),bool) if design=='all40' else summit
    lat,lon=np.deg2rad(d.lat.values),np.deg2rad(d.lon.values)
    distance=12742*np.arcsin(np.sqrt(np.sin((lat[:,None]-lat)/2)**2+np.cos(lat[:,None])*np.cos(lat)*np.sin((lon[:,None]-lon)/2)**2))
    def train(ids):
        pick=trainable.copy()
        if design=='buffer':pick&=distance[ids].min(0)>100
        if design=='region':pick&=~d.region.isin(d.region.iloc[ids]).values
        pick[ids]=False
        assert pick.sum()>=3 and not pick[ids].any()
        return pick
    for name,cols in methods.items():
        X=d[cols].to_numpy(float);y=d.observed.to_numpy()
        assert np.isfinite(X).all()
        pred=np.array([model(X,y,train([i]),[i],alpha)[0] for i in test])
        meta=[km,design,alpha,name]
        if km==50 and alpha==10 and design=='summits':
            for i,p in zip(test,pred):preds.append([d.id[i],d['name'][i],name,y[i],p,d.future[i],d.dry[i]])
        for target in ['observed','future','dry','dense']:
            v=d[target].values[test];ok=np.isfinite(v)
            e=100*(pred[ok]-v[ok])
            scores.append(meta+[target,len(e),np.abs(e).mean(),np.sqrt((e**2).mean()),e.std(),spearmanr(pred[ok],v[ok])[0]])
        if design=='region':continue
        for i,j in zip(*np.triu_indices(len(test),1)):
            ids=test[[i,j]]
            u,v=model(X,y,train(ids),ids,alpha)
            for target in ['observed','future','dry']:
                a0,b0=d[target].values[ids]
                if not np.isfinite(a0+b0) or a0==b0:continue
                pairs.append(meta+[target,d.id[ids[0]],d.id[ids[1]],(1+np.sign((u-v)*(a0-b0)))/2,abs(u-v-a0+b0)*100,d.region[ids[0]]==d.region[ids[1]]])
for km,b in x.groupby('km'):
    f=pd.DataFrame([dict(id=k,km=km,**stats(g)) for k,g in b.groupby('id')])
    assert (f.n==48).all() and len(f)==40
    features.append(f)
    d=a.merge(f,on='id',validate='1:1')
    short={k:M[k] for k in ['terrain','full']}
    run(d,km,'summits',10,M if km==50 else short)
    if km==50:
        for design in ['buffer','all40','region']:run(d,km,design,10,short)
        for alpha in [3,30]:run(d,km,'summits',alpha,short)
pd.concat(features).to_csv('wind_inputs.csv',index=False,float_format='%.8f')
key='km design alpha model target'.split()
pd.DataFrame(scores,columns=key+'n MAE RMSE centeredRMSE rho'.split()).to_csv('wind_scores.csv',index=False,float_format='%.6f')
pd.DataFrame(preds,columns='id name model observed predicted future dry'.split()).to_csv('wind_predictions.csv',index=False,float_format='%.7f')
p=pd.DataFrame(pairs,columns=key+'i j hit differenceMAE same'.split())
p.groupby(key).agg(n=('hit','size'),wins=('hit','sum'),rate=('hit','mean'),mae=('differenceMAE','mean')).to_csv('wind_pairs.csv',float_format='%.7f')
p[p.same].groupby(key).agg(n=('hit','size'),wins=('hit','sum'),rate=('hit','mean')).to_csv('wind_within.csv',float_format='%.7f')
# Dry-only model, using the DWD precipitation masks at the same predictor dates.
b=x[x.km==50]
dryrows=[]
for k,g in b[b.id.isin(a.loc[a.dry.notna(),'id'])].groupby('id'):
    slots=pd.read_csv('vis/dry_'+k+'.csv',parse_dates=['DATE']).DATE
    dryrows.append(dict(id=k,**stats(g[g.slot.isin(slots)])))
dryset=a.merge(pd.DataFrame(dryrows),on='id')
assert len(dryset)==19 and (dryset.n>=28).all()
dryset['observed']=dryset.dry
dryset['future']=np.nan
dryset['dense']=np.nan
report=[]
for mode in ['summits','all19']:
    main=dryset.type.eq('summit').values
    yy=dryset.dry.values
    for name in ['terrain','wind','supply','inversion','full']:
        X=dryset[M[name]].to_numpy()
        pred=[]
        for i in np.flatnonzero(main):
            tr=main.copy() if mode=='summits' else np.ones(len(main),bool)
            tr[i]=False
            pred.append(model(X,yy,tr,[i],10)[0])
        hit=[]
        for i,j in zip(*np.triu_indices(len(main),1)):
            if main[i] and main[j]:
                tr=main.copy() if mode=='summits' else np.ones(len(main),bool)
                tr[[i,j]]=False
                u,v=model(X,yy,tr,[i,j],10)
                hit.append((1+np.sign((u-v)*(yy[i]-yy[j])))/2)
        err=100*(pred-yy[main])
        report.append([mode,name,len(err),abs(err).mean(),err.std(),spearmanr(pred,yy[main])[0],sum(hit),len(hit)])
pd.DataFrame(report,columns='train model n MAE centeredRMSE rho wins pairs'.split()).to_csv('wind_rainless.csv',index=False,float_format='%.6f')
