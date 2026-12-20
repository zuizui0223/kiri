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
 q=d[d.z>=300]
 la,lo=np.radians(q.y.values),np.radians(q.x.values)
 A=12742*np.arcsin(np.sqrt(np.sin((la[:,None]-la)/2)**2+np.cos(la[:,None])*np.cos(la)*np.sin((lo[:,None]-lo)/2)**2))<=125
 np.fill_diagonal(A,False)
 print('TRIPLES',root,np.trace(np.linalg.matrix_power(A.astype(int),3))//6)
 print('TERRAIN',root,len(d),(d.z>=300).sum(),d.sep.min())
 print(d[['key','name','x','y','z','n']].to_string(index=False)[:2200])
 for lim in [300,0]:
  for km in [125,250]:
   groups=sets(d[d.z>=lim],km)
   print('AVAILABLE',root,lim,km,len(groups),sum(map(len,groups)))
 return d

def prepare(root,prof):
 d=inventory(root)
 h=read(root,'hours.csv.gz',dtype={'id':str},parse_dates=['t'])
 p=[np.load(f,allow_pickle=False) for f in sorted(Path(prof).rglob('prof*.npz'))]
 cat=pd.read_csv('catalog/baseline.csv',dtype={'key':str})
 keys=cat[cat.yr==d.yr.iloc[0]].key
 assert len(p)==12 and all(a['z'].shape[1]==len(keys) for a in p)
 ii=pd.Index(keys).get_indexer(d.key)
 assert (ii>=0).all()
 t=pd.DatetimeIndex(np.concatenate([a['t'] for a in p]))
 assert len(t)==t.nunique()==288 and (t.year==d.yr.iloc[0]).all()
 z,c,dep=[np.concatenate([a[k][:,ii] for a in p]) for k in ['z','c','dep']]
 assert np.all(np.diff(z,axis=2)>0)
 daylight=np.array([solar_elevation(dt,d.x.values,d.y.values)>0 for dt in t])
 sat=expit((1-(dep-4.5*np.clip((d.z.values-z[:,:,0]+10)/1000,-1,1)))/.5)
 d['sat']=np.nanmean(np.where(daylight,sat,np.nan),0)
 d['below']=np.mean(z[:,:,0]-10>d.z.values,axis=0)
 def layers(Z,C):
  mask=C>=.2
  begin=np.where(mask&~np.r_[False,mask[:-1]])[0]
  end=np.where(mask&~np.r_[mask[1:],False])[0]
  def cross(i,j):return Z[i]+(.2-C[i])*(Z[j]-Z[i])/(C[j]-C[i])
  return [(cross(i,i-1) if i else Z[0]-10,cross(j,j+1) if j<len(Z)-1 else Z[j],i,j) for i,j in zip(begin,end)]
 def calc(j):
  freq=[];nc=0;hit=0;top=0
  for k in np.where(daylight[:,j])[0]:
   Z=z[k,j];C=c[k,j]
   height=d.z.iloc[j]
   L=layers(Z,C)
   nc+=len(L)
   score=0.
   for base,ceiling,lo,hi in L:
    top+=int(hi==len(Z)-1)
    if base<=height<=ceiling:
     score=np.interp(height,Z,C)
     hit+=1
   freq.append(score)
  return np.mean(freq),len(freq),nc,hit,top
 d[['physical','day_n','layers','inside','open_top']]=np.array([calc(j) for j in range(len(d))])
 print('SUPPORT',root,d[['below','physical','sat','layers','inside']].mean().to_dict())
 frames=[]
 for panel,lim,km in [('main',300,125),('pairs',300,125),('terrain',0,125),('wide',300,250),('terrainwide',0,250)]:
  for gid,g in enumerate(sets(d[d.z>=lim],km,2 if panel=='pairs' else 3)):
   g=g.copy()
   common=h[h.id.isin(g.key)].pivot(index='t',columns='id',values='fog').dropna()
   g['paired_n']=len(common)
   g['paired_months']=common.index.month.nunique()
   g['paired']=g.key.map(common.mean())
   g['panel']=panel;g['gid']=gid
   frames.append(g)
 d.to_csv('out/'+root+'.csv',index=False)
 if not frames:return pd.DataFrame()
 return pd.concat(frames)['panel gid yr key x y z h30 relief sep n months fog paired_n paired_months paired cif_day sat physical below day_n layers inside open_top'.split()]
def score(data):
 rows=[]
 for (yr,panel,gid),g in data.groupby(['yr','panel','gid']):
  b=g.cif_day.values*100
  p=g.physical.values*100
  mu=b.mean()
  rank=np.sort(b)[g.sat.values.argsort().argsort()]
  def bound(v):
   v=v-v.mean()
   if v.std()<1e-10:return np.full(len(v),mu)
   return mu+v*min(1,mu/-v.min(),(100-mu)/v.max())
  v=bound((rank-mu)*(p.std()/b.std())) if b.std()>1e-10 else b
  direct=bound(p)
  assert abs(v.mean()-mu)<1e-9 and abs(direct.mean()-mu)<1e-9
  for target in ['fog','paired']:
   if target=='paired' and (g.paired_n.min()<100 or g.paired_months.min()<10):continue
   y=g[target].values*100
   for model,a in [('flat',np.full(len(b),mu)),('mci',b),('rank',rank),('layer',v),('direct',direct)]:
    rho=spearmanr(y,a).statistic if np.ptp(y)>0 and np.ptp(a)>1e-10 else np.nan
    rows.append([yr,panel,gid,target,model,len(b),np.std(a-y),rho,np.std(y),np.std(a),abs(np.std(y)-np.std(a)),np.std(p),g.paired_n.iloc[0]])
 s=pd.DataFrame(rows,columns='yr panel gid target model n rmse rho obs_sd pred_sd sd_error phys_sd common'.split())
 for (yr,panel,target),u in s.groupby(['yr','panel','target']):
  g=data[(data.yr==yr)&(data.panel==panel)&data.gid.isin(u.gid)]
  r=u.pivot(index='gid',columns='model',values='rho')[['layer','mci','direct']].dropna()
  print('CHECK',yr,panel,target,len(g),sum(g.below==1),sum(g.physical==0),sum(g.groupby('gid').below.max()==0),len(r),r.mean().round(4).tolist())
 print('SCORES');print(s.to_csv(index=False,float_format='%.10g'));print('ENDSCORES')
 s.to_csv('out/scores.csv',index=False)
 print('SUMMARY')
 print(s.groupby(['yr','panel','target','model']).agg(groups=('gid','size'),n=('n','sum'),rmse=('rmse','mean'),rho=('rho','mean'),defined=('rho','count'),obs_sd=('obs_sd','mean'),pred_sd=('pred_sd','mean')).to_csv(float_format='%.8g'))
 print('ENDSUMMARY')
 return s
if Path('results/layer_data.csv').exists():
 d=pd.read_csv('results/layer_data.csv',dtype={'key':str},float_precision='round_trip')
else:
 d=pd.concat([prepare('a','prof'),prepare('b','now')],ignore_index=True)
if len(d):
 print('DATA');print(d.to_csv(index=False,float_format='%.17g'));print('ENDDATA')
 d.to_csv('out/data.csv',index=False)
 s=score(d)
 if Path('results/layer_scores.csv').exists():
  pd.testing.assert_frame_equal(s,pd.read_csv('results/layer_scores.csv'),check_dtype=False,atol=1e-6,rtol=1e-6)
  print('VERIFIED',len(s))
else:print('NO GROUPS')
