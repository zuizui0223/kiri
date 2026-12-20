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



saved=Path('results/jp_split_0.csv')
if not saved.exists():
 from global_land_mask import globe
 from scipy.ndimage import label,binary_erosion
 from scipy.spatial import cKDTree
 from shapely import Polygon,contains_xy
 root=Path('input')
 def get(pattern,**kw):
  return pd.concat([pd.read_csv(p,**kw) for p in sorted(root.rglob(pattern))],ignore_index=True)
 z=get('eligible.csv',dtype={'key':str})
 h=get('paths.csv',dtype={'station':str})
 h=h.loc[h.groupby('station').peak.idxmax()].rename(columns={'station':'key'})
 z=z.merge(h[['key','peak','rad','angle30','h30','relief']],validate='many_to_one')
 print('META',z.groupby(['era','prior','scored']).size())
 print('HIGH',z[z.z>=500][['key','name','era','z','h30','prior','scored']].to_string(index=False))
 z=z[(z.relief>=300)&((z.h30-z.z).abs()<=100)].copy()
 r=z.drop_duplicates('key').copy()
 a=get('env*.csv.gz',dtype={'key':str},parse_dates=['t'])
 assert a.groupby('key').size().eq(576).all() and not a.duplicated(['key','t']).any()
 a=a.merge(r[['key','x','y','z']],validate='many_to_one')
 assert len(a)==len(r)*576
 a['day']=False
 for t,g in a.groupby('t'):
  a.loc[g.index,'day']=solar_elevation(t,g.x,g.y)>0
 a=a[a.day].copy()
 a['sat']=expit((1-(a['T']-a.D-4.5*((a.z-a.h)/1000).clip(-1,1)))/.5)
 lat=np.arange(20,50,.01)
 lon=np.arange(117,152,.01)
 Y,X=np.broadcast_arrays(lat[:,None],lon[None,:])
 reg,_=label(globe.is_ocean(Y,X))
 sea=reg==reg[500,2800]
 assert sea.mean()>.45
 yy,xx=np.where(sea&~binary_erosion(sea))
 def xyz(x,y):
  x,y=np.radians(x),np.radians(y)
  return np.c_[np.cos(y)*np.cos(x),np.cos(y)*np.sin(x),np.sin(y)]
 px=r.x-r.rad*np.cos(np.radians(r.angle30))/(111*np.cos(np.radians(r.y)))
 py=r.y-r.rad*np.sin(np.radians(r.angle30))/111
 r['coast']=12742*np.arcsin(cKDTree(xyz(lon[xx],lat[yy])).query(xyz(px,py))[0]/2)
 r['slope']=r.peak/r.coast.clip(lower=1)
 pac=Polygon([(122,20),(152,20),(152,44),(145,43),(142,41),(141,36),(139,35),(136,34),(134,33.5),(132,33),(131,31),(128,28),(122,24)])
 js=Polygon([(128,34),(131,34),(135,35.5),(139,38),(140,41),(142,45.5),(138,48),(130,42),(128,38)])
 sp=np.hypot(a.U,a.V)
 npac=np.zeros(len(a));njs=np.zeros(len(a))
 for km in range(25,251,25):
  x=a.x-km*a.U/sp.clip(lower=.1)/(111*np.cos(np.radians(a.y)))
  y=a.y-km*a.V/sp.clip(lower=.1)/111
  wet=sea[np.rint((y-20)*100).astype(int),np.rint((x-117)*100).astype(int)]
  npac+=wet&contains_xy(pac,x,y)
  njs+=wet&contains_xy(js,x,y)
 m=a.t.dt.month
 a['front']=m.isin([6,7,9,10])&(a.lcc>=.5)&(a.grad>=3)
 a['pacific']=m.isin([6,7,8])&(a.D>=291.15)&(sp>=2)&((a.V>0)|(a.U<0))&(npac>=2)
 a['winter']=m.isin([12,1,2])&(a['T']<=278.15)&(sp>=2)&(a.U>0)&(a.V<0)&(njs>=2)
 a['overlap']=a.front&a.pacific
 flags=['front','pacific','winter']
 for k in flags:a['omit_'+k]=a.sat.where(~a[k])
 f=a.groupby('key')[['sat','overlap']+flags+['omit_'+k for k in flags]].mean()
 f=f.join(r.set_index('key')[['coast','slope']])
 d=z['key name area x y z h30 relief peak era last prior scored n months fog cif_day'.split()].join(f,on='key')
 assert d.notna().all().all()
 for i,ix in enumerate(np.array_split(d.index,6)):
  print('DATA'+str(i));print(d.loc[ix].to_csv(index=False,float_format='%.15g'));print('DONE'+str(i))
else:
 d=pd.concat([pd.read_csv(p,dtype={'key':str}) for p in sorted(Path('results').glob('jp_split_?.csv'))],ignore_index=True)
d.to_csv('out/sites.csv',index=False)
print('COUNTS',d.groupby(['era','prior','scored','area']).size())
print('NEW',d[~d.prior][['era','area','name','z','fog','n']].to_string(index=False))

rows=[]
for panel,keep in [('fresh',~d.prior),('unscored',~d.scored),('old',d.scored),('all',d.n>0)]:
 for (era,area),g in d[keep].groupby(['era','area']):
  g=g.sort_values(['months','n'],ascending=False).drop_duplicates(['x','y']).reset_index(drop=True)
  if len(g)<3:continue
  b=g.cif_day.values*100
  y=g.fog.values*100
  i,j=np.triu_indices(len(g),1)
  la,lo=np.radians(g.y.values),np.radians(g.x.values)
  dist=12742*np.arcsin(np.sqrt(np.sin((la[i]-la[j])/2)**2+np.cos(la[i])*np.cos(la[j])*np.sin((lo[i]-lo[j])/2)**2))
  near=(dist<=125)&(y[i]!=y[j])&((era=='early')|(g['last'].values[i]==g['last'].values[j]))
  for model in ['base','sat','omit_front','omit_pacific','omit_winter']:
   x=b.copy()
   if model!='base':x[g.sort_values([model,'key']).index]=np.sort(b)
   assert np.array_equal(np.sort(b),np.sort(x))
   rho=spearmanr(x,y).statistic if np.ptp(y) and np.ptp(x) else np.nan
   win=(.5+.5*np.sign((x[i]-x[j])*(y[i]-y[j])))[near].sum()
   gain=np.round(((b-y)-(b-y).mean())**2-((x-y)-(b-y).mean())**2,10)
   slope=spearmanr(g.slope,gain).statistic if np.ptp(gain)>1e-10 else np.nan
   rows.append([panel,era,area,model,len(g),np.std(x-y),rho,near.sum(),win,slope,np.sum(abs(x-b)>1e-9)])
s=pd.DataFrame(rows,columns='panel era area model n rmse rho pairs wins slope_rho moved'.split())
print('SCORES');print(s.to_csv(index=False,float_format='%.10g'));print('ENDSCORES')
s.to_csv('out/scores.csv',index=False)
print('SUMMARY')
print(s.groupby(['panel','era','model']).agg(groups=('n','size'),n=('n','sum'),rmse=('rmse','mean'),rho=('rho','mean'),defined=('rho','count'),pairs=('pairs','sum'),wins=('wins','sum'),slope=('slope_rho','mean')).to_csv(float_format='%.6g'))
print('ENDSUMMARY')
if saved.exists():
 pd.testing.assert_frame_equal(pd.read_csv('results/jp_split_scores.csv',dtype={'wins':float}).drop(columns='slope_rho'),s.drop(columns='slope_rho'),atol=1e-6,rtol=1e-6)
 print('VERIFIED',len(s))

if saved.exists():
 from scipy.cluster.hierarchy import linkage,fcluster
 from scipy.spatial.distance import squareform
 fresh=d[~d.prior].copy()
 keys=fresh.groupby('key').size()
 for label,u in [('modern',fresh[(fresh.era=='latest')&(fresh['last']==2024)]),('common',fresh[fresh.key.isin(keys[keys==2].index)]),('fresh',fresh),('noHokkaido',fresh[fresh.area!='Hokkaido']),('thinned',fresh),('compact',fresh)]:
  for era,v in u.groupby('era'):
   rows=[]
   for area,g in v.groupby('area'):
    g=g.sort_values(['months','n'],ascending=False).drop_duplicates(['x','y']).reset_index(drop=True)
    if len(g)<3:continue
    la,lo=np.radians(g.y.values),np.radians(g.x.values)
    dist=12742*np.arcsin(np.sqrt(np.sin((la[:,None]-la)/2)**2+np.cos(la[:,None])*np.cos(la)*np.sin((lo[:,None]-lo)/2)**2))
    if label=='compact':g['cl']=fcluster(linkage(squareform(dist,checks=False),method='complete'),125,criterion='distance')
    else:g['cl']=1
    if label=='thinned':
     take=[]
     for i in g.index:
      if all(dist[i,j]>10 for j in take):take.append(i)
     g=g.loc[take]
    for _,q in g.groupby('cl'):
     if len(q)<3:continue
     b=q.cif_day.values*100;y=q.fog.values*100
     a=np.sort(b)[q.sat.values.argsort().argsort()]
     assert abs(a.mean()-b.mean())<1e-10
     rho=lambda z:spearmanr(z,y).statistic if np.ptp(y)>0 else np.nan
     rows.append([len(q),np.std(b-y),np.std(a-y),rho(b),rho(a),(q.z>=500).sum(),(q.z<100).sum(),q.overlap.mean()])
     if label=='fresh':
      print('FLAG',era,area,q[['front','pacific','winter','overlap']].mean().round(4).tolist(),q['last'].min(),q['last'].max())
   if rows:
    x=np.array(rows)
    print('SENS',label,era,len(x),x[:,0].sum(),np.nanmean(x[:,1:5],axis=0),x[:,5:7].sum(axis=0))
    if label=='fresh':
     for k in [1,3]:
      delta=x[:,k+1]-x[:,k]
      delta=delta[np.isfinite(delta)]
      print('CI',era,k,np.quantile(np.random.default_rng(77).choice(delta,(10000,len(delta))).mean(axis=1),[.025,.975]))
   else:print('SENS',label,era,'no groups')
