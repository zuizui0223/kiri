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


d=pd.concat([pd.read_csv(p,dtype={'key':str}) for p in sorted(Path('results').glob('range_points_*.csv'))],ignore_index=True)
if Path('results/saturation.csv').exists():
 f=pd.read_csv('results/saturation.csv',dtype={'key':str})
else:
 x=pd.concat([pd.read_csv(p,dtype={'key':str},parse_dates=['t']) for p in sorted(Path('env').rglob('env*.csv.gz'))],ignore_index=True)
 assert len(x)==193*576 and x.t.nunique()==576 and not x.duplicated(['key','t']).any()
 x=x.merge(d[d.period=='day'][['key','z','net','x','y']],on='key',validate='many_to_one')
 x['period']='night'
 for t,g in x.groupby('t'):
  x.loc[g.index,'period']=np.where(solar_elevation(t,g.x,g.y)>0,'day','night')
 dz=(x.z-x.h).clip(-1000,1000)/1000
 stability=(x.period=='night')*np.exp(-x.speed/3-x.blh.clip(lower=0)/250)
 gradient=((x.upper-x['T'])*1000/(x.zh-x.h-2)).clip(-6.5,10)
 cooling=2*stability*(-x.net/100).clip(0,1)
 dep=x['T']-x.D
 adjusted=dep-4.5*dz
 inversion=adjusted+stability*(gradient+6.5)*dz
 for k,b in [('surface',dep),('lapse',adjusted),('inversion',inversion),('sat',inversion-cooling)]:
  x[k]=expit((1-b)/.5)
 x['cool']=cooling
 x['dz']=dz
 f=x.groupby(['key','period'])[['surface','lapse','inversion','sat','cool','dz']].mean().reset_index()
 print('FEATURES')
 print(f.to_csv(index=False,float_format='%.12f'))
 print('ENDFEATURES')
 f.to_csv('out/saturation.csv',index=False)
d=d.merge(f,on=['key','period'],validate='one_to_one')
assert len(d)==386
w=.5*d.below_lowest_level_share
for k in ['surface','lapse','inversion','sat']:
 d['m_'+k]=d.base+w*(d[k]-d.base)
d['ungated']=(d.base+d.sat)/2
d.to_csv('out/paired.csv',index=False)
main=(d.gap<=100)&(d.relief>=300)
from scipy.cluster.hierarchy import linkage,fcluster
from scipy.spatial.distance import squareform
d['range']=d.area
for area,g in d[main&(d.period=='day')].groupby('area'):
 if len(g)<2:continue
 la,lo=np.radians(g.y.values),np.radians(g.x.values)
 dist=12742*np.arcsin(np.sqrt(np.sin((la[:,None]-la)/2)**2+np.cos(la[:,None])*np.cos(la)*np.sin((lo[:,None]-lo)/2)**2))
 labels=fcluster(linkage(squareform(dist,checks=False),method='complete'),125,criterion='distance')
 for key,label in zip(g.key,labels):d.loc[d.key==key,'range']=area+'_'+str(label)
rows=[]
for panel,keep,y in [('main',main,'fog'),('compact',main,'fog'),('full',main&(d.below_lowest_level_share>=.99999),'fog'),('partial',main&(d.below_lowest_level_share<.99999),'fog'),('all_relief',d.gap<=100,'fog'),('unfiltered',d.z.notna(),'fog'),('unaligned',d.relief>=300,'fog'),('humid',main,'humid')]:
 for (area,p),g in d[keep].groupby(['range' if panel=='compact' else 'area','period']):
  if len(g)<3:continue
  v=g[y].values*100
  i,j=np.triu_indices(len(g),1)
  la,lo=np.radians(g.y.values),np.radians(g.x.values)
  dist=12742*np.arcsin(np.sqrt(np.sin((la[i]-la[j])/2)**2+np.cos(la[i])*np.cos(la[j])*np.sin((lo[i]-lo[j])/2)**2))
  ok=v[i]!=v[j]
  near=ok&(dist<=125)
  if panel=='main' and p=='day':print('GROUP',area,len(g),int(g.strict.sum()),int(g.outside.sum()),round(np.median(dist)),int((dist<=125).sum()))
  g=g.copy()
  g['constant']=(1-.5*g.below_lowest_level_share)*g.base+.5*g.below_lowest_level_share*g.sat.mean()
  g['half']=.5*g.base
  for k in ['constant','half','base','m_surface','m_lapse','m_inversion','m_sat','ungated','sat']:
   x=g[k].values*100
   wins=.5+.5*np.sign((x[i]-x[j])*(v[i]-v[j]))
   rho=spearmanr(x,v).statistic if np.ptp(v)>0 and np.ptp(x)>0 else np.nan
   rows.append([panel,p,area,k,len(g),np.std(x-v),rho,ok.sum(),wins[ok].sum(),near.sum(),wins[near].sum(),np.mean(abs(x-g.base.values*100))])
s=pd.DataFrame(rows,columns='panel period area model n rmse rho pairs wins near nearwins shift'.split())
s.to_csv('out/scores.csv',index=False)

r=s.groupby(['panel','period','model']).agg({'area':'size','n':'sum','rmse':'mean','rho':'mean','pairs':'sum','wins':'sum','near':'sum','nearwins':'sum'}).reset_index()
print('SUMMARY')
print(r.to_csv(index=False,float_format='%.7f'))
print('ENDSUMMARY')
r.to_csv('out/summary.csv',index=False)
for (panel,p),g in s[s.panel.isin(['main','compact','full','partial'])].groupby(['panel','period']):
 b=g[g.model=='base'].set_index('area')
 a=g[g.model=='m_sat'].set_index('area')
 diff=a[['rmse','rho']]-b[['rmse','rho']]
 print('BOTH',panel,p,diff[(diff.rmse<0)&(diff.rho>0)].index.tolist())
 for k in diff:
  x=diff[k].dropna().values
  if len(x):print('CI',panel,p,k,len(x),x.mean(),np.quantile(np.random.default_rng(77).choice(x,(10000,len(x))).mean(1),[.025,.975]))

original=pd.read_csv('results/below_summary.csv')
pd.testing.assert_frame_equal(original,r[~r.model.isin(['constant','half'])].reset_index(drop=True),atol=1e-6,rtol=1e-6)
print('Verified primary')
from scipy.stats import rankdata
rng=np.random.default_rng(141)
for p in ['day','night']:
 err=[];rank=[]
 for area,g in d[main&(d.period==p)].groupby('area'):
  if len(g)<3:continue
  y=g.fog.values
  w=.5*g.below_lowest_level_share.values
  sat=g.sat.values
  perm=rng.permuted(np.tile(sat,(5001,1)),axis=1)
  perm[0]=sat
  x=(1-w)*g.base.values+w*perm
  err.append((x-y).std(1)*100)
  a=rankdata(x,axis=1);b=rankdata(y)
  if b.std()>0:rank.append((((a-a.mean(1)[:,None])/a.std(1)[:,None])*((b-b.mean())/b.std())).mean(1))
 for k,x in [('rmse',np.mean(err,0)),('rho',np.mean(rank,0))]:
  print('SHUFFLE',p,k,x[0],np.quantile(x[1:],[.025,.5,.975]),np.mean(x<=x[0]) if k=='rmse' else np.mean(x>=x[0]))
 print('CONTROLS',p,r[(r.period==p)&(r.panel=='main')&r.model.isin(['constant','half'])].to_string(index=False))
