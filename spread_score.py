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


import json
from spread_lock import features
from scipy.cluster.hierarchy import linkage,fcluster
from scipy.spatial.distance import squareform
coef=json.loads(Path('results/spread_lock.json').read_text())
saved=Path('results/spread_sites.csv')
if saved.exists():
 d=pd.read_csv(saved,dtype={'key':str})
else:
 frames=[]
 for p in sorted(Path('env').rglob('paths.csv')):
  h=pd.read_csv(p,dtype={'station':str})
  assert h.groupby('station').size().eq(72).all()
  g=pd.read_csv(p.parent/'eligible.csv',dtype={'key':str})
  frames.append(g.join(h.groupby('station').mean(numeric_only=True),on='key'))
 d=pd.concat(frames,ignore_index=True)
 d['base']=np.where(d.period=='day',d.cif_day,d.cif_night)
 d['gap']=(d.z-d.h30).abs()
 assert not d.duplicated(['key','period']).any() and d.groupby('key').size().eq(1).all()
 x=pd.concat([pd.read_csv(p,dtype={'key':str},parse_dates=['t']) for p in sorted(Path('env').rglob('env*.csv.gz'))],ignore_index=True)
 assert len(x)==x.key.nunique()*576 and x.t.nunique()==576 and not x.duplicated(['key','t']).any()
 print("CANDIDATES",x.key.nunique())
 x=x.merge(d[d.period=='day'][['key','z','net','x','y']],on='key',validate='many_to_one')
 x['period']='night'
 for t,g in x.groupby('t'):
  x.loc[g.index,'period']=np.where(solar_elevation(t,g.x,g.y)>0,'day','night')
 dz=(x.z-x.h).clip(-1000,1000)/1000
 x['sat']=expit((1-(x['T']-x.D-4.5*dz))/.5)
 f=x[x.period=='day'].groupby('key').sat.mean().reset_index()
 assert len(x)==len(d)*576 and len(f)==d.key.nunique()
 d=d.merge(f,on='key',validate='many_to_one')
 d=d[['key','CTRY','name','x','y','z','sep','h30','relief','gap','n','months','fog','base','strict','below_lowest_level_share','sat']]
 print('QC',len(d),(d.gap<=100).sum(),(d.relief>=300).sum())
 d=d[(d.gap<=100)&(d.relief>=300)].copy()
 d=d.sort_values('key').reset_index(drop=True)
 print('SITES');print(d.to_csv(index=False,float_format='%.16g'));print('ENDSITES')
assert d.key.is_unique and d.sep.min()>10 and d.z.min()>=300 and d[['sat','fog','base']].notna().all().all()
print('SAMPLE',len(d),d.sep.min(),d.strict.sum())
d.to_csv('out/sites.csv',index=False)
rows=[];preds=[]
for panel,radius,df in [('main',125,d),('wide',250,d),('high',125,d[d.z>=500]),('strict',125,d[d.strict])]:
 if len(df)<3:continue
 la,lo=np.radians(df.y.values),np.radians(df.x.values)
 dist=12742*np.arcsin(np.sqrt(np.sin((la[:,None]-la)/2)**2+np.cos(la[:,None])*np.cos(la)*np.sin((lo[:,None]-lo)/2)**2))
 labels=fcluster(linkage(squareform(dist,checks=False),method='complete'),radius,criterion='distance')
 for gid,g in df.groupby(labels):
  if len(g)<3:continue
  g=g.sort_values(['sat','key']).copy()
  b=g.base.values*100
  y=g.fog.values*100
  r=np.sort(b)
  mu=b.mean()
  target=max(0,np.expm1(coef['intercept']+np.dot(coef['beta'],(features(g)-coef['center'])/coef['scale'])))
  scale=1;cap=False
  if b.std()>1e-12:
   requested=max(.01,target/b.std())
   scale=min(requested,mu/(mu-r.min()),(100-mu)/(r.max()-mu))
   cap=scale<requested
  v=mu+scale*(r-mu)
  assert abs(v.mean()-mu)<1e-10 and v.min()>=-1e-10 and v.max()<=100+1e-10
  assert np.array_equal(np.sign(np.diff(r)),np.sign(np.diff(v)))
  block=str(int(g.x.mean()//10))+'/'+str(int(g.y.mean()//10))
  preds.append(g.assign(panel=panel,gid=gid,ranked=r/100,spread=v/100))
  i,j=np.triu_indices(len(g),1)
  ok=y[i]!=y[j]
  for k,a in [('base',b),('ranked',r),('spread',v)]:
   rho=spearmanr(a,y).statistic if np.ptp(a)>0 and np.ptp(y)>0 else np.nan
   wins=.5+.5*np.sign((a[i]-a[j])*(y[i]-y[j]))
   rows.append([panel,gid,block,'+'.join(sorted(set(g.CTRY.fillna('NA')))),len(g),k,np.std(a-y),rho,abs(a.std()-y.std()),a.std(),y.std(),target,scale,int(cap),ok.sum(),wins[ok].sum(),abs(mu-a.mean())])
s=pd.DataFrame(rows,columns='panel gid block countries n model rmse rho sd_error pred_sd obs_sd target scale capped pairs wins drift'.split())
assert len(s)>0
pd.concat(preds).to_csv('out/predictions.csv',index=False)
s.to_csv('out/groups.csv',index=False)
print('GROUPS');print(s.to_csv(index=False,float_format='%.12g'));print('ENDGROUPS')
print('DRIFT',s.drift.max())
print('SUMMARY')
print(s.groupby(['panel','model']).agg(groups=('gid','size'),n=('n','sum'),defined=('rho','count'),rmse=('rmse','mean'),rho=('rho','mean'),sd_error=('sd_error','mean'),pred_sd=('pred_sd','mean'),obs_sd=('obs_sd','mean'),capped=('capped','sum'),pairs=('pairs','sum'),wins=('wins','sum')).to_csv(float_format='%.8g'))
print('ENDSUMMARY')
for name,t in s.groupby('panel'):
 a=t[t.model=='spread'].set_index('gid')
 for ref in ['base','ranked']:
  b=t[t.model==ref].set_index('gid')
  diff=a[['rmse','rho','sd_error']]-b[['rmse','rho','sd_error']]
  print('BOTH',name,ref,((diff.rmse<0)&(diff.rho>0)).sum(),(diff.rmse<0).sum(),(diff.sd_error<0).sum())
  for k in diff:
   z=diff[k].dropna()
   if z.empty:continue
   agg=z.groupby(a.block).agg(['sum','size'])
   pick=np.random.default_rng(77).integers(0,len(agg),(10000,len(agg)))
   sims=agg['sum'].values[pick].sum(1)/agg['size'].values[pick].sum(1)
   print('CI',name,ref,k,len(z),len(agg),z.mean(),np.quantile(sims,[.025,.975]))
if saved.exists():
 pd.testing.assert_frame_equal(pd.read_csv('results/spread_groups.csv',dtype={'wins':float}),s,check_dtype=False,atol=1e-7,rtol=1e-7)
 print('VERIFIED',len(s))

diag=[]
for (panel,gid),g in pd.concat(preds).groupby(['panel','gid']):
 b=g.base.to_numpy()*100
 r=g.ranked.to_numpy()*100
 a=g.spread.to_numpy()*100
 y=g.fog.to_numpy()*100
 f=b.mean()
 scale=a.std()/b.std() if b.std()>1e-10 else 1
 for k,v in [('flat',b*0+f),('half',f+.5*(r-f)),('scale_only',f+scale*(b-f)),('spread',a),('base',b)]:
  diag.append([panel,gid,k,np.std(v-y),np.mean((v-y)**2),abs(v.std()-y.std()),np.ptp(y)>0])
q=pd.DataFrame(diag,columns='panel gid model rmse mse sd_error varies'.split())
print('DIAGNOSTICS')
print(q.groupby(['panel','model']).agg(rmse=('rmse','mean'),mse=('mse','mean'),sd_error=('sd_error','mean')).to_csv(float_format='%.8g'))
print('ENDDIAGNOSTICS')
for panel,g in q.groupby('panel'):
 t=g.pivot(index='gid',columns='model',values='rmse')
 print('BEAT',panel,(t.drop(columns='spread').sub(t.spread,axis=0)>1e-9).sum().to_dict())
 w=s[(s.panel==panel)&(s.model=='spread')].set_index('gid')
 u=s[(s.panel==panel)&(s.model=='base')].set_index('gid')
 for k in ['rmse','rho']:
  dx=(w[k]-u[k]).dropna()
  print('LOO',panel,k,[(int(i),round(float(dx.drop(i).mean()),5)) for i in dx.index])
 print('VARIES',panel,g[g.varies].groupby('model').rmse.mean().to_dict())
q.to_csv('out/controls.csv',index=False)
