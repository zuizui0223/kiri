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

rows=[]
details=[]
for gid,g in enumerate(sets(d,125,3)):
 # Each group is fixed by complete-linkage distance alone.
 common=hours[hours.id.isin(g.key)].pivot(index='t',columns='id',values='fog').dropna()
 sampled=common.index.intersection(times)
 cols=d.index.get_indexer(g.index)
 clock=times.get_indexer(sampled)
 # Exact common daylight hours in both meteorological and ground data.
 sampled=sampled[daylight[np.ix_(clock,cols)].all(axis=1)]
 clock=times.get_indexer(sampled)
 print('GROUP',gid,len(g),len(common),len(sampled),sampled.month.nunique(),g.name.tolist())
 if len(sampled)<100 or sampled.month.nunique()<10:continue
 y=common.loc[sampled,g.key].mean().to_numpy(dtype=float)*100
 val=scores[np.ix_(clock,cols)].mean(axis=0)*100
 anomaly=val-val.mean()
 mu=g.cif_day.mean()*100
 if anomaly.std()>0:anomaly*=min(1,mu/(-anomaly.min()),(100-mu)/anomaly.max())
 def rho(x):return spearmanr(np.asarray(x,dtype=float),y).statistic if np.ptp(x)>0 and np.ptp(y)>0 else np.nan
 rows.append(dict(gid=gid,n=len(g),hours=len(sampled),months=sampled.month.nunique(),flat=y.std(),model=np.std(y-anomaly),mci_rho=rho(g.cif_day),model_rho=rho(anomaly),below=g.unsupported.mean(),obs_sd=y.std(),pred_sd=anomaly.std(),keys=' '.join(g.key)))
 for j,station in enumerate(g.itertuples()):
  details.append(dict(gid=gid,key=station.key,name=station.name,obs=y[j],physical=val[j],corrected=mu+anomaly[j],mci=100*station.cif_day))
r=pd.DataFrame(rows)
print('RESULTS');print(r.to_csv(index=False));print('ENDRESULTS')
r.to_csv('out/scores.csv',index=False)
pd.DataFrame(details).to_csv('out/group_stations.csv',index=False)
if len(r):
 print('OVERALL',len(r),r.n.sum(),r.flat.mean(),r.model.mean())
 common=r.dropna(subset=['mci_rho','model_rho'])
 print('RANK',len(common),common.mci_rho.mean(),common.model_rho.mean())
