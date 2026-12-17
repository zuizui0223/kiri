from spatial import data,features,nn,StandardScaler,haversine_distances
import numpy as np,pandas as pd,glob
axis=np.arange(-48,49)*90
radius=np.hypot(axis[:,None],axis[None,:])
positions={}
for p in sorted(glob.glob('input/*/wide*.npz')):
 with np.load(p) as a:
    for sid,h in zip(a['station'],a['values']):
        assert sid not in positions
        core=h[radius<=270]
        def valley(r):
            ring=h[(radius>r/2)&(radius<=r)]
            if np.isfinite(core).mean()<.8 or np.isfinite(ring).mean()<.8:return np.nan
            return np.arcsinh((np.nanmedian(ring)-np.nanmedian(core))/25)
        positions[sid]=[valley(1440),valley(4050)]
def augment(v):
    cool=(v.stability_proxy_K>0)&(v.wind10_ms<3)
    foglike=cool&(v.surface_rh_water>=.9)
    q=pd.DataFrame({'stable':cool,'moist':foglike}).groupby(v.STATION).mean()
    q[['near','far']]=np.array([positions[s] for s in q.index])
    q['wet_near']=q.moist*q.near
    q['wet_far']=q.moist*q.far
    return q
extra=['stable','moist','near','far','wet_near','wet_far']
def coord(d):return np.radians(d[['LATITUDE','LONGITUDE']].values)
def fit(pool,test,reg,src):
    tr=pool[pool.regime==reg];te=test[test.regime==reg].copy()
    assert not set(tr.STATION)&set(te.STATION)
    h=tr.ELEVATION.to_numpy()
    dist=haversine_distances(coord(tr))*6371
    mask=(dist>=1)&(dist<=200)&(np.abs(h[:,None]-h)<=100)
    y=np.log(tr.obs.to_numpy()+.001)
    z=(y-y.mean())/y.std()
    te['panel']=src
    te['train_pairs']=int((mask&(y[:,None]>y)).sum())
    print(src,reg,len(tr),te.train_pairs.iloc[0],len(te),flush=True)
    for add,names in [(False,['pair','local']),(True,['cold','both'])]:
        f=features+(extra if add else [])
        med=tr[f].median()
        scale=StandardScaler().fit(tr[f].fillna(med))
        X,T=[scale.transform(u[f].fillna(med)).clip(-4,4) for u in (tr,te)]
        for name,m in zip(names,[None,mask]):
            te[name]=np.mean([nn(X,z,T,1,s,m) for s in range(8)],0)
    return te
if __name__=='__main__':
 train=data('regional',16618562655,augment)
 pred=[]
 for src,k in [('regionaltest',16620115927),('globaltest',16611130362)]:
    test=data(src,k,augment)
    dist=haversine_distances(coord(train),coord(test)).min(1)*6371
    pool=train[(dist>=100)&~train.STATION.isin(test.STATION)]
    for reg in ['day','night']:pred.append(fit(pool,test,reg,src))
 df=pd.concat(pred,ignore_index=True)
 old=pd.read_csv('predictions.csv',dtype={'STATION':str})
 keys=['panel','regime','STATION']
 assert df[keys].equals(old[keys]) and len(df)==475
 np.testing.assert_allclose(df[['obs','pair']],old[['obs','pair']],atol=1e-7)
 df[keys+['transfer_block','ELEVATION','train_pairs','obs','pair','local','cold','both']].to_csv('local.csv',index=False)
