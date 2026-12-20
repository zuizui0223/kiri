import pandas as pd,numpy as np,os,glob
from scipy.special import expit
from scipy.stats import spearmanr
from pathlib import Path
os.makedirs('out',exist_ok=True)
def solar_elevation(t: pd.Timestamp, lon, lat):
    g = 2 * np.pi / 365 * (t.day_of_year - 1 + (t.hour + t.minute / 60 - 12) / 24)
    eq = 229.18 * (.000075 + .001868 * np.cos(g) - .032077 * np.sin(g) - .014615 * np.cos(2 * g) - .040849 * np.sin(2 * g))
    dec = (.006918 - .399912 * np.cos(g) + .070257 * np.sin(g) - .006758 * np.cos(2 * g) + .000907 * np.sin(2 * g)
           - .002697 * np.cos(3 * g) + .00148 * np.sin(3 * g))
    ha = np.deg2rad((t.hour * 60 + t.minute + eq + 4 * np.asarray(lon)) / 4 - 180)
    p = np.deg2rad(np.asarray(lat))
    return np.rad2deg(np.arcsin(np.clip(np.sin(p) * np.sin(dec) + np.cos(p) * np.cos(dec) * np.cos(ha), -1, 1)))


from scipy.cluster.hierarchy import linkage,fcluster
from scipy.spatial.distance import squareform
def read(root,pat,**kw):
 return pd.concat([pd.read_csv(p,**kw) for p in sorted(Path(root).rglob(pat))],ignore_index=True)
def sets(df,km,minimum=3):
 if len(df)<minimum:return []
 la,lo=np.radians(df.y.values),np.radians(df.x.values)
 dist=12742*np.arcsin(np.sqrt(np.sin((la[:,None]-la)/2)**2+np.cos(la[:,None])*np.cos(la)*np.sin((lo[:,None]-lo)/2)**2))
 labels=fcluster(linkage(squareform(dist,checks=False),method='complete'),km,criterion='distance')
 return [g for _,g in df.groupby(labels) if len(g)>=minimum]
def inventory(root):
 d=read(root,'eligible.csv',dtype={'key':str})
 h=read(root,'paths.csv',dtype={'station':str}).groupby('station')[['relief','h30']].mean()
 d=d.join(h,on='key')
 assert d.key.is_unique and d.yr.nunique()==1 and d.sep.min()>10
 print('QC',root,len(d),(d.z>=300).sum(),(d.relief>=300).sum(),d.yr.iloc[0])
 d=d[(abs(d.h30-d.z)<=100)&(d.relief>=300)].copy().sort_values('key')
 print('TERRAIN',root,len(d),(d.z>=300).sum(),d.sep.min())
 print(d[['key','name','x','y','z','n']].to_string(index=False)[:2200])
 for lim in [300,0]:
  for km in [125,250]:
   groups=sets(d[d.z>=lim],km)
   print('AVAILABLE',root,lim,km,len(groups),sum(map(len,groups)))
 return d


d=inventory('obs')
hours=read('obs','hours.csv.gz',dtype={'id':str},parse_dates=['t'])
paths=read('obs','paths.csv',dtype={'station':str}).pivot(index='station',columns='angle30',values='net')
profiles=[np.load(f) for f in sorted(Path('env').rglob('prof*.npz'))]
idx=pd.Index(profiles[0]['key']).get_indexer(d.key)
assert (idx>=0).all() and len(profiles)==12
def array(name):
 return np.concatenate([p[name][:,idx] for p in profiles])
times=pd.DatetimeIndex(np.concatenate([p['t'] for p in profiles]))
assert times.nunique()==len(times) and times.year.min()==d.yr.iloc[0]
z,c=array('z'),array('c')
u,v=array('u'),array('v')
direction=(np.rint(np.degrees(np.arctan2(v,u))/5).astype(int)%72)
uphill=np.maximum(0,paths.loc[d.key].values[np.arange(len(d)),direction])
# Cloud layers anchored by inversion retain absolute height. Cooling attaches the
# layer to local ground. Cross-slope ascent displaces the layer upward.
inv=np.clip(array('inversion')/3,0,1)
cool=np.clip(array('cooling')/3,0,1)
wind=np.clip(np.hypot(u,v)/5,0,1)
ground=z[:,:,0]-10
shift=(1-inv)*(cool*(d.z.values-ground)+(1-cool)*wind*uphill)
scores=np.zeros_like(shift)
for i,j in np.ndindex(scores.shape):
 height=d.z.iloc[j]-shift[i,j]
 if height>=ground[i,j] and height<=z[i,j,-1]:
  cover=np.interp(height,z[i,j],c[i,j])
  scores[i,j]=cover if cover>=0.2 else 0
daylight=np.array([solar_elevation(t,d.x.values,d.y.values)>0 for t in times])
d['pred']=np.nanmean(np.where(daylight,scores,np.nan),axis=0)
d['unsupported']=np.nanmean(np.where(daylight,d.z.values-shift<ground,np.nan),axis=0)
print('SITES',len(d),'year',d.yr.unique(),flush=True)
d.to_csv('out/stations.csv',index=False)


# Lowest cloud base in the fixed shifted profile. No cloud is represented by infinity.
from scipy.spatial.distance import cdist
cloud_base=np.full(scores.shape,np.inf)
for time_i,site_i in np.ndindex(scores.shape):
    cloud=c[time_i,site_i]
    height=z[time_i,site_i]
    cloud_indices=np.flatnonzero(cloud>=0.2)
    if cloud_indices.size:
        k=cloud_indices[0]
        if k==0:
            base=ground[time_i,site_i]
        else:
            base=height[k-1]+(0.2-cloud[k-1])*(height[k]-height[k-1])/(cloud[k]-cloud[k-1])
        cloud_base[time_i,site_i]=base+shift[time_i,site_i]
supported=(d.z.values-shift>=ground)&(d.z.values-shift<=z[:,:,-1])
groups=[]
for gid,g in enumerate(sets(d,125,3)):
    common=hours[hours.id.isin(g.key)].pivot(index='t',columns='id',values='fog').dropna()
    sampled=common.index.intersection(times)
    cols=d.index.get_indexer(g.index)
    clock=times.get_indexer(sampled)
    sampled=sampled[daylight[np.ix_(clock,cols)].all(axis=1)]
    clock=times.get_indexer(sampled)
    if len(sampled)<100 or sampled.month.nunique()<10:
        continue
    y=common.loc[sampled,g.key].mean().to_numpy(dtype=float)*100
    mci=g.cif_day.to_numpy(dtype=float)*100
    mu=mci.mean()
    assert np.std(mci)>0
    shape=(mci-mu)/np.std(mci)
    sup=supported[np.ix_(clock,cols)]
    base=cloud_base[np.ix_(clock,cols)]
    cloud_present=np.isfinite(base)
    # Regional median cloud-base height on each sampled hour with any modeled cloud.
    regional=np.array([np.median(row[np.isfinite(row)]) if np.isfinite(row).any() else np.inf for row in base])
    finite=regional[np.isfinite(regional)]
    base_sd=float(np.std(finite)) if len(finite) else 0.
    elev=g.z.to_numpy(dtype=float)
    relief=float(np.std(elev))
    support=float(sup.mean())
    # Expected difference in cloud-base crossing frequency between elevations.
    # No-cloud hours contribute zero. Multiply by common support, since the
    # cloud-base distribution cannot establish surface contact below the grid.
    potential=(regional[:,None]<=elev[None,:]).mean(axis=0)*100
    crossing_sd=float(np.std(potential))
    # Ratio of spatial and temporal scales; bounded to one.
    ratio=relief/np.hypot(relief,base_sd) if relief or base_sd else 0.
    physical_sd=float(np.std(scores[np.ix_(clock,cols)].mean(axis=0)*100))
    # Optimum training amplitude in percentage points for the frozen MCI ordering.
    # Observed frequency is only used when fitting on other groups.
    optimal=max(0.,float(np.mean(shape*(y-y.mean()))))
    # Positive amplitudes preserve all original MCI ranks and ties.
    cap=min(mu/(-shape.min()),(100-mu)/shape.max())
    features=np.array([ratio,support,crossing_sd])
    groups.append(dict(gid=gid,g=g,y=y,mci=mci,shape=shape,mu=mu,cap=cap,features=features,
                  optimal=optimal,base_sd=base_sd,relief=relief,support=support,
                  crossing_sd=crossing_sd,physical_sd=physical_sd,ratio=ratio,n=len(g),
                  hours=len(sampled),months=sampled.month.nunique(),
                  lat=g.y.mean(),lon=g.x.mean()))
assert len(groups)>=3
# Predefined ridge penalty: four unit-variance observations, intercept unpenalized.
# Every feature standardization and amplitude fit uses training mountain groups only.
def predict(train,test):
    x=np.stack([r['features'] for r in train])
    y=np.array([r['optimal'] for r in train])
    center=x.mean(axis=0)
    scale=x.std(axis=0)
    scale[scale<1e-9]=1.
    q=(x-center)/scale
    beta=np.linalg.solve(q.T@q+4*np.eye(q.shape[1]),q.T@(y-y.mean()))
    return float(y.mean()+((test['features']-center)/scale)@beta)
def distance(a,b):
    la,lb=np.radians([a['lat'],b['lat']])
    dx=np.radians(a['lon']-b['lon'])
    return 12742*np.arcsin(np.sqrt(np.sin((la-lb)/2)**2+np.cos(la)*np.cos(lb)*np.sin(dx/2)**2))
def bound(amplitude,r):
    return min(r['cap'],max(1e-6,amplitude))
def rho(x,y):
    return spearmanr(x,y).statistic if np.ptp(x)>0 and np.ptp(y)>0 else np.nan
rows=[]
feature_rows=[]
site_rows=[]
for r in groups:
    train=[a for a in groups if a['gid']!=r['gid']]
    buffered=[a for a in train if distance(a,r)>=125]
    amps={
        'flat':0.,
        'mci':np.std(r['mci']),
        'physical_rank':r['physical_sd'],
        'cloud_crossing':r['crossing_sd']*r['support'],
        'lomo_constant':np.mean([a['optimal'] for a in train]),
        'lomo_physics':predict(train,r),
    }
    if len(buffered)>=3:
        amps['buffer_constant']=np.mean([a['optimal'] for a in buffered])
        amps['buffer_physics']=predict(buffered,r)
    feature_rows.append({k:r[k] for k in ['gid','n','hours','months','base_sd','relief','support','ratio','crossing_sd','physical_sd','optimal']}|{'n_train':len(train),'n_buffer':len(buffered)})
    for name,amp in amps.items():
        # Keep baseline MCI numerically identical and the flat baseline constant.
        if name=='mci':
            pred=r['mci']
        elif name=='flat':
            pred=np.full(r['n'],r['mu'])
        else:
            pred=r['mu']+r['shape']*bound(amp,r)
            assert np.array_equal(pd.Series(pred).rank().values,pd.Series(r['mci']).rank().values)
        assert np.allclose(pred.mean(),r['mu']) and (pred>=-1e-8).all() and (pred<=100+1e-8).all()
        y=r['y']
        rows.append(dict(gid=r['gid'],n=r['n'],hours=r['hours'],model=name,rmse=np.std(y-pred),absolute_rmse=np.sqrt(np.mean((y-pred)**2)),rho=rho(pred,y),obs_sd=np.std(y),pred_sd=np.std(pred),amplitude_requested=amp,train_groups=len(buffered) if name.startswith('buffer') else len(train) if name.startswith('lomo') else 0))
        for k,station in enumerate(r['g'].itertuples()):
            site_rows.append(dict(gid=r['gid'],key=station.key,model=name,observed=y[k],predicted=pred[k],mci=r['mci'][k]))
result=pd.DataFrame(rows)
features=pd.DataFrame(feature_rows)
features.to_csv('out/features.csv',index=False)
result.to_csv('out/scores.csv',index=False)
pd.DataFrame(site_rows).to_csv('out/stations_rank.csv',index=False)
print('FEATURES');print(features.to_csv(index=False));print('ENDFEATURES')
print('SCORES');print(result.to_csv(index=False));print('ENDSCORES')
# Identical group comparisons with exploratory group-bootstrap intervals.
rng=np.random.default_rng(7081)
wide=result.pivot(index='gid',columns='model',values='rmse')
for model in wide.columns:
    if model=='flat':continue
    q=wide[['flat',model]].dropna()
    delta=q[model]-q.flat
    boot=rng.choice(delta.to_numpy(),size=(50000,len(delta)),replace=True).mean(axis=1)
    lo,hi=np.quantile(boot,[.025,.975])
    print('COMPARE',model,len(q),q.flat.mean(),q[model].mean(),delta.mean(),lo,hi,int((delta<-1e-9).sum()),int((delta>1e-9).sum()))
print('RANK',result.groupby('model').rho.mean().to_dict())
