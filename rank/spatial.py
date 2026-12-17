import numpy as np, pandas as pd, glob
from scipy.special import expit
from scipy.stats import spearmanr,rankdata
from sklearn.metrics.pairwise import haversine_distances
from sklearn.linear_model import Ridge
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.preprocessing import StandardScaler
def solar_elevation(slot,lon,lat):
    # Approximate astronomical illumination, not measured radiation.
    g=2*np.pi/365*(slot.dayofyear-1+(slot.hour+slot.minute/60-12)/24)
    eq=229.18*(.000075+.001868*np.cos(g)-.032077*np.sin(g)-.014615*np.cos(2*g)-.040849*np.sin(2*g))
    dec=.006918-.399912*np.cos(g)+.070257*np.sin(g)-.006758*np.cos(2*g)+.000907*np.sin(2*g)-.002697*np.cos(3*g)+.00148*np.sin(3*g)
    ha=np.deg2rad((slot.hour*60+slot.minute+slot.second/60+eq+4*np.asarray(lon))/4-180)
    p=np.deg2rad(np.asarray(lat))
    return np.rad2deg(np.arcsin(np.clip(np.sin(p)*np.sin(dec)+np.cos(p)*np.cos(dec)*np.cos(ha),-1,1)))

def read(p):return pd.read_csv(p,dtype={'STATION':str})
refs=pd.concat([read(p) for p in sorted(glob.glob('input/*/ref*.csv'))])
old=read('input/16839292018/joined.csv.gz')
old.slot=pd.to_datetime(old.slot,utc=True)
cols=['ELEVATION','height_offset_m','surface_t_K','surface_depression_K','surface_rh_water','wind10_ms','stability_proxy_K','era5_lowest_cloud_fraction','era5_lowest_rh_water','era5_cloud_fraction_near','era5_max_rh_near','era5_lowest_lwc','era5_max_lwc_near','wet','stillwet']
def data(src,k,augment=None):
 d=read(f'input/{k}/surface_route_pairs.csv.gz')
 d.slot=pd.to_datetime(d.slot,utc=True)
 a=solar_elevation(pd.DatetimeIndex(d.slot),d.LONGITUDE,d.LATITUDE)
 d['wet']=(d.surface_depression_K<1).astype(float)
 d['stillwet']=d.wet*(d.wind10_ms<3)
 out=[]
 for reg,mask in [('day',a>=10),('night',a<=-5)]:
    v=d[mask].copy()
    if src.endswith('test'):
        name=reg+('/regional' if src=='regionaltest' else '/outside')
        v=v.merge(old.loc[old.panel==name,['STATION','slot','north','tab','physics_calibrated','wind','transfer_block']],on=['STATION','slot'],validate='1:1')
    g=v.groupby('STATION')
    x=g[cols].mean().join(g[cols[2:-2]].std().add_suffix('_sd'))
    x=x.join(g[['LATITUDE','LONGITUDE']].median()).assign(n=g.size(),regime=reg)
    if augment is not None: x=x.join(augment(v))
    if src.endswith('test'):
        x=x.join(g[['north','tab','physics_calibrated','wind']].mean()).join(g.transfer_block.first())
    r=refs.query('source==@src and regime==@reg and step==3 and eligible==True').set_index('STATION')
    x=x[x.n>=15].join(r[['events','known']],how='inner',validate='1:1')
    x['obs']=x.events/x.known
    out.append(x)
 return pd.concat(out).reset_index()
features=cols+[c+'_sd' for c in cols[2:-2]]
def nn(X,y,T,rank,seed,mask=None):
 rng=np.random.default_rng(seed)
 p=[rng.normal(size=(i,j))*np.sqrt(2/(i+j)) if i else np.zeros(j) for i,j in [(X.shape[1],24),(0,24),(24,12),(0,12),(12,1),(0,1)]]
 m=[0]*6;v=[0]*6
 def forward(x):
    h=np.tanh(x@p[0]+p[1]);z=np.tanh(h@p[2]+p[3])
    return h,z,(z@p[4]+p[5]).ravel()
 i,j=np.where(y[:,None]>y[None,:])
 if mask is not None:
    keep=mask[i,j]
    i,j=i[keep],j[keep]
    assert len(i)>0
 for step in range(1,101):
    h,z,f=forward(X)
    grad=(f-y)/len(y)
    if rank:
        w=expit(f[j]-f[i])/len(i)
        grad+=np.bincount(j,w,len(y))-np.bincount(i,w,len(y))
    c=grad[:,None];b=(c@p[4].T)*(1-z*z);a=(b@p[2].T)*(1-h*h)
    for k,g in enumerate([X.T@a,a.sum(0),h.T@b,b.sum(0),z.T@c,c.sum(0)]):
        g+=.001*p[k]
        m[k]=.9*m[k]+.1*g;v[k]=.999*v[k]+.001*g*g
        p[k]-=.005*m[k]/(1-.9**step)/(np.sqrt(v[k]/(1-.999**step))+1e-8)
 return forward(T)[2]
if __name__=='__main__':
 train=data('regional',16618562655)
 pred=[]
 for src,k in [('regionaltest',16620115927),('globaltest',16611130362)]:
  test=data(src,k)
  coord=lambda f:np.radians(f[['LATITUDE','LONGITUDE']].values)
  dist=haversine_distances(coord(train),coord(test)).min(1)*6371
  pool=train[(dist>=100)&~train.STATION.isin(test.STATION)]
  for reg in ['day','night']:
     tr=pool[pool.regime==reg];te=test[test.regime==reg].copy()
     print(src,reg,len(tr),len(te),te.transfer_block.nunique(),(te.ELEVATION>=500).sum(),flush=True)
     assert len(tr)>60 and not set(tr.STATION)&set(te.STATION)
     med=tr[features].median()
     scale=StandardScaler().fit(tr[features].fillna(med))
     X,T=[scale.transform(u[features].fillna(med)).clip(-4,4) for u in (tr,te)]
     y=np.log(tr.obs.to_numpy()+.001)
     z=(y-y.mean())/y.std()
     te['panel']=src;te['train_n']=len(tr)
     for name,model in [('ridge',Ridge(alpha=30)),('trees',ExtraTreesRegressor(n_estimators=250,min_samples_leaf=5,random_state=7))]:
         te[name]=model.fit(X,z).predict(T)
     for rank,name in enumerate(['mlp','pair']):
         te[name]=np.mean([nn(X,z,T,rank,s) for s in range(8)],0)
     pred.append(te)
 df=pd.concat(pred,ignore_index=True)
 models=['physics_calibrated','north','wind','tab','ridge','trees','mlp','pair']
 df[['panel','regime','STATION','transfer_block','n','train_n','ELEVATION','known','events','obs']+models].to_csv('predictions.csv',index=False)
 for key,d in df.groupby(['panel','regime']):
  print(key,[round(spearmanr(d.obs,d[m]).statistic,3) for m in models])
