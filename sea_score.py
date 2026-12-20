from pathlib import Path
import pandas as pd,numpy as np
from scipy.stats import spearmanr
Path('out').mkdir(exist_ok=True)
d=pd.concat([pd.read_csv(p,dtype={'key':str}).assign(panel=panel) for panel in ['rank','persist'] for p in sorted(Path('results').glob(panel+'_points_*.csv'))],ignore_index=True)
d=d[d.period=='day'].reset_index(drop=True)
assert d.key.is_unique and len(d)==404
saved=Path('results/sea_sites.csv')
if not saved.exists():
 from global_land_mask import globe
 from scipy.ndimage import label,binary_erosion
 from scipy.spatial import cKDTree
 step=.025
 lat=np.arange(-90,90,step)+step/2
 lon=np.arange(-180,180,step)+step/2
 mask=np.empty((len(lat),len(lon)),bool)
 for i in range(0,len(lat),80):
  y,x=np.broadcast_arrays(lat[i:i+80,None],lon[None,:])
  mask[i:i+80]=globe.is_ocean(y,x)
 reg,_=label(mask)
 sea=reg==reg[int(90/step),int(150/step)]
 assert sea.mean()>.5
 yy,xx=np.where(sea&~binary_erosion(sea))
 def xyz(x,y):
  x,y=np.radians(x),np.radians(y)
  return np.c_[np.cos(y)*np.cos(x),np.cos(y)*np.sin(x),np.sin(y)]
 dst=cKDTree(xyz(lon[xx],lat[yy])).query(xyz(d.x,d.y))[0]
 d['km']=12742*np.arcsin(dst/2)
 del reg,mask
 h=pd.concat([pd.read_csv(p,dtype={'station':str}) for p in Path('terrain').rglob('paths.csv')])
 h=h[h.station.isin(d.key)].rename(columns={'station':'key'})
 assert len(h)==72*len(d)
 a=pd.concat([pd.read_csv(p,dtype={'key':str},parse_dates=['t']) for p in Path('met').rglob('env*.csv.gz')],ignore_index=True)
 assert len(a)==404*576 and not a.duplicated(['key','t']).any() and a.groupby('key').size().eq(576).all()
 a=a.merge(d[['key','x','y']],on='key',validate='many_to_one')
 a['angle30']=(np.rint(np.degrees(np.arctan2(a.V,a.U))/5).astype(int)%72)*5
 a=a.merge(h[['key','angle30','net']],on=['key','angle30'],validate='many_to_one')
 assert len(a)==404*576 and a.net.notna().all()
 speed=np.hypot(a.U,a.V)
 count=np.zeros(len(a))
 for km in range(10,101,10):
  X=a.x-km*a.U/speed.clip(lower=.01)/(111*np.cos(np.radians(a.y)))
  Y=a.y-km*a.V/speed.clip(lower=.01)/111
  count+=sea[((Y+90)/step).astype(int),(((X+180)%360)/step).astype(int)]
 marine=(count>=2)&(speed>=1)
 warm=a.t.dt.month.between(5,9).where(a.y>=0,~a.t.dt.month.between(4,10))
 def vap(k):
  return 610.94*np.exp(17.625*(k-273.15)/(k-30.11))
 a['flux']=(marine*speed*vap(a.D)/(461.5*a['T'])*1000).where(warm)
 a['vpd']=(vap(a['T'])-vap(a.D)).clip(lower=0)/1000
 a['rise']=(marine&(a.net>0)).astype(float)
 feat=d[['key','km']].join(a.groupby('key')[['flux','vpd','rise']].mean(),on='key')
 assert feat.notna().all().all()
 print('SITES')
 print(feat.to_csv(index=False,float_format='%.14g'))
 print('ENDSITES')
else:feat=pd.read_csv(saved,dtype={'key':str})
feat.to_csv('out/sites.csv',index=False)
d=d.drop(columns=['km'],errors='ignore').merge(feat,on='key',validate='one_to_one')
assert len(d)==404
rows=[]
for (panel,area),g in d.groupby(['panel','area']):
 if len(g)<3:continue
 g=g.sort_values(['sat','key'])
 b=g.base.to_numpy()*100
 r=np.sort(b)
 y=g.fog.to_numpy()*100
 gain=np.std(b-y)-np.std(r-y)
 rho=spearmanr(r,y).statistic-spearmanr(b,y).statistic if np.ptp(y)*np.ptp(b)>0 else np.nan
 rows.append([panel,area,len(g),g.x.mean(),g.y.mean(),gain,rho,-np.log1p(g.km).mean(),g.flux.mean(),-g.vpd.mean(),g.rise.mean()])
w=pd.DataFrame(rows,columns='panel area n lon lat error_gain rank_gain coast flux humidity rise'.split())
assert len(w)==53 and w.n.sum()==381
ref=pd.read_csv('results/rank_regions.csv')
ref=ref[(ref.panel=='main')&(ref.period=='day')].pivot(index='area',columns='model',values=['rmse','rho'])
q=w[w.panel=='rank'].set_index('area').loc[ref.index]
assert np.allclose(q.error_gain,ref.rmse.base-ref.rmse.ranked,atol=1e-7)
assert np.allclose(q.rank_gain,ref.rho.ranked-ref.rho.base,atol=1e-7,equal_nan=True)
print('WINDOWS')
print(w.to_csv(index=False,float_format='%.9g'))
print('ENDWINDOWS')
w.to_csv('out/windows.csv',index=False)
out=[]
for scope,g in [('rank',w[w.panel=='rank']),('persist',w[w.panel=='persist']),('pool',w),('noJapan',w[~w.area.str.startswith('Japan') & (w.area!='Hokkaido')])]:
 for target in ['error_gain','rank_gain']:
  f=g.dropna(subset=[target]).copy()
  features=['coast','flux','humidity','rise']
  z=f[features+[target]].rank()
  z=(z-z.mean())/z.std()
  blocks,ix=np.unique(np.floor(f[['lon','lat']].values/10),axis=0,return_inverse=True)
  weights=np.random.default_rng(77).multinomial(len(blocks),np.ones(len(blocks))/len(blocks),size=10000)[:,ix.ravel()]
  weights=np.vstack([np.ones(len(f)),weights])
  for mode,cols in [('single',[k]) for k in features]+[('joint',features)]:
   X=np.c_[np.ones(len(f)),z[cols].values]
   if f.panel.nunique()>1:X=np.c_[X,(f.panel=='rank').astype(float)]
   M=np.einsum('bn,ni,nj->bij',weights,X,X,optimize=True)
   B=(weights*z[target].values)@X
   ok=np.linalg.matrix_rank(M)==X.shape[1]
   assert ok[0] and ok.sum()>9500
   co=np.linalg.solve(M[ok],B[ok,:,None])[:,:,0]
   for j,k in enumerate(cols):
    v=co[1:,j+1]
    out.append([scope,target,mode,k,len(f),len(blocks),co[0,j+1],*np.quantile(v,[.025,.975,.003125,.996875])])
o=pd.DataFrame(out,columns='scope target mode feature n blocks beta lo hi adjlo adjhi'.split())
print('EFFECTS')
print(o.to_csv(index=False,float_format='%.9g'))
print('ENDEFFECTS')
o.to_csv('out/effects.csv',index=False)
if saved.exists():
 pd.testing.assert_frame_equal(o,pd.read_csv('results/sea_effects.csv'),atol=1e-6,rtol=1e-6)
 print('VERIFIED',len(o))
 for label,sub in [('minusWest',w[w.area!='JapanWest']),('minusJapan',w[~w.area.str.startswith('Japan') & (w.area!='Hokkaido')]),('all',w)]:
  print('COUNTS',label,len(sub),sub.rank_gain.count(),((sub.error_gain>1e-10)&(sub.rank_gain>1e-10)).sum())
  for t in ['error_gain','rank_gain']:
   a=sub.dropna(subset=[t])
   X=a[['coast','flux','humidity','rise',t]].rank()
   X=(X-X.mean())/X.std()
   print('SENS',label,t,[round(np.linalg.lstsq(np.c_[np.ones(len(a)),X[k],(a.panel=='rank').astype(float)],X[t],rcond=None)[0][1],4) for k in X.columns[:-1]])
   print('CORR',label,t,X.flux.corr(X.rise))
