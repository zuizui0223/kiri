"""Fixed stage-3 models; spatial interpolation of predicted probabilities."""
import numpy as np,pandas as pd,joblib,sys
from pathlib import Path
from realfog_fit2 import era,wind,ens,TER,STAGE3,stage3
from sklearn.metrics import roc_auc_score
from fog6era import slots
out=Path('out');out.mkdir(exist_ok=True)
hours=[3,9,12,15,18,21]
def one(folder,pattern):
 files=list(Path(folder).rglob(pattern))
 assert len(files)==1,(folder,pattern,len(files))
 return files[0]
def season(t):return int(5<=t.month<=10)
def load():
 assert STAGE3
 return joblib.load(one('f2','models.joblib'))
def data(part,prefix):
 x=dict(np.load(one('ex',f'{prefix}_{part:02d}.npz')))
 t=pd.DatetimeIndex(x['t'])
 assert list(t)==slots(part,18),(part,len(t))
 return x,t+pd.Timedelta(hours=9)
def project(G,M,part):
 X,T=data(part,'box')
 totals=np.zeros((2,6,len(G)),dtype='f')
 n=np.zeros((2,6),int)
 for t in T:n[season(t),hours.index(t.hour)]+=1
 for start in range(0,len(G),45000):
  d=G.iloc[start:start+45000]
  y,x=(X['la'][0]-d.la.values)*4,(d.lo.values-X['lo'][0])*4
  i,j=np.floor(y).astype(int),np.floor(x).astype(int)
  assert i.min()>=0 and j.min()>=0 and i.max()+1<len(X['la']) and j.max()+1<len(X['lo'])
  a,b=y-i,x-j
  I=np.concatenate([i,i,i+1,i+1]);J=np.concatenate([j,j+1,j,j+1])
  weights=np.stack([(1-a)*(1-b),(1-a)*b,a*(1-b),a*b])
  z=np.tile(d.z.values,4)
  terrain=np.tile(d[TER].values,(4,1))
  Q=np.tile(d[['k'+str(h) for h in range(18)]].values,(4,1))
  for k,t in enumerate(T):
   met={v:(u[k][:,I,J].T if u.ndim==4 else u[k][I,J]) for v,u in X.items() if v.startswith('e_')}
   f=pd.DataFrame(era(met,z))
   f[TER]=terrain
   f['lift'],f['rise']=wind(f.u.values,f.v.values,Q[:,:16],Q[:,16],Q[:,17],z)
   p=(weights*ens(M,f).reshape(4,-1)).sum(0)
   assert np.isfinite(p).all()
   totals[season(t),hours.index(t.hour),start:start+len(d)]+=p
  print('computed',part,start+len(d),'of',len(G),flush=True)
 return totals,n
def stations(M):
 g=pd.read_pickle(one('p2','st.pkl'))
 g['s']=g.s.astype(str)
 g['elev']=g.e/1000
 g['above']=(g.e-g.zm)/1000
 g['pos']=(g.e-g.zlo)/(g.zhi-g.zlo).clip(lower=1)
 rows=[]
 for k in range(18):
  x,t=data(k,'st')
  assert (x['s']==g.s.values).all()
  f=era(x,g.e.values[None,:])
  d=pd.DataFrame({a:np.broadcast_to(v,(len(t),len(g))).ravel() for a,v in f.items()})
  d['s']=np.tile(g.s,len(t));d['t']=np.repeat((t-pd.Timedelta('9h')).values,len(g))
  rows.append(d)
 o=pd.read_pickle(one('jp','obs.pkl'))[['s','t','vis']]
 o['s']=o.s.astype(str);o['t']=o.t.astype('datetime64[ns]')
 d=pd.concat(rows).merge(g[['s',*TER]],on='s').merge(o.dropna().drop_duplicates(['s','t']),on=['s','t'])
 d=stage3(d,g)
 d['p']=ens(M,d);d['fog']=d.vis<1000
 h=d.t+pd.Timedelta('9h')
 d['hour']=h.dt.hour;d['season']=h.dt.month.between(5,10)
 scores=[]
 for (s,k,w),a in d.groupby(['s','hour','season']):
  scores.append(dict(station=s,hour=k,warm=w,n=len(a),obs=a.fog.mean(),pred=a.p.mean(),auc=roc_auc_score(a.fog,a.p) if a.fog.nunique()>1 else np.nan))
 r=pd.DataFrame(scores)
 r.to_csv(out/'station.csv',index=False)
 a=r[r.n>=20].copy();a['ae']=abs(a.obs-a.pred)
 summary=a.groupby('hour').agg(stations=('station','nunique'),n=('n','sum'),obs=('obs','mean'),pred=('pred','mean'),mae=('ae','mean'),auc=('auc','mean'),auc_cells=('auc','count'))
 print(summary.to_string())
 summary.to_csv(out/'validation.csv')
def sites():
 M=load()
 stations(M)
 g=pd.read_pickle('land/jp.pkl')
 v=pd.concat([pd.read_csv(p,usecols=['i','j']) for p in Path('env').glob('*.csv')]).drop_duplicates()
 g=g.merge(v,on=['i','j'])
 S=N=0
 for k in range(18):
  s,n=project(g,M,k)
  S=S+s;N=N+n
 assert (N==90).all()
 d=g[['i','j']].copy()
 for w in range(2):
  for k,h in enumerate(hours):d[f'f{w}_{h}']=S[w,k]/90
 d.to_pickle('sites.pkl')
def tile(k):
 g=pd.read_pickle('land/jp.pkl')
 s,n=project(g,load(),k)
 np.savez_compressed(out/f'sum{k}.npz',s=s,n=n)
def merge():
 import rasterio
 from rasterio.transform import from_origin
 g=pd.read_pickle('land/jp.pkl')
 S=N=0
 for k in range(18):
  x=np.load(one('parts',f'sum{k}.npz'))
  S=S+x['s'].astype(float);N=N+x['n']
 assert (N==90).all() and np.isfinite(S).all() and S.min()>=0 and S.max()<=90.001
 for w,label in enumerate(['nov-apr','may-oct']):
  file=out/f'Japan_RealFog_trial_{label}_500m.tif'
  with rasterio.open(file,'w',driver='GTiff',width=5000,height=4400,count=6,dtype='uint16',compress='deflate',tiled=True,nodata=65535,crs='EPSG:4326',transform=from_origin(122,46,.005,.005)) as dst:
   dst.update_tags(status='Research trial only',period='1991-2020',units='probability times 10000',samples=90,season=label)
   for j,h in enumerate(hours):
    a=np.full((4400,5000),65535,'uint16')
    a[g.i.values,g.j.values]=np.rint(S[w,j]/90*10000).astype('uint16')
    dst.write(a,j+1);dst.set_band_description(j+1,f'{h:02d} JST')
  with rasterio.open(file) as src:
   for j in range(6):assert np.max(abs(src.read(j+1)[g.i.values,g.j.values]/10000-S[w,j]/90))<.000051
 print('verified',len(g),N.tolist())
if __name__=='__main__':
 if sys.argv[1]=='tile':tile(int(sys.argv[2]))
 elif sys.argv[1]=='sites':sites()
 else:merge()
