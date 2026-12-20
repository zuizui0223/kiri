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


old=Path('results/rank_exclusions.csv')
prior=pd.read_csv(old if old.exists() else 'old/prior.csv',dtype={'key':str})
assert prior.key.is_unique and len(prior)==1541
if not old.exists():
 print('OLD')
 print(prior.to_csv(index=False))
 print('ENDOLD')
if Path('results/rank_points_0.csv').exists():
 d=pd.concat([pd.read_csv(p,dtype={'key':str}) for p in sorted(Path('results').glob('rank_points_*.csv'))],ignore_index=True)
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
 assert not d.duplicated(['key','period']).any() and d.groupby('key').size().eq(2).all()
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
 assert len(x)==len(d)*288 and len(f)==d.key.nunique()
 d=d.merge(f,on='key',validate='many_to_one')
 d=d['area key x y z h30 relief gap period n months fog base strict below_lowest_level_share net sat'.split()]
 print('ELIGIBLE',d.key.nunique(),x.key.nunique())
 assert not d.key.isin(prior.key).any()
 d=d[(d.gap<=100)&(d.relief>=300)].reset_index(drop=True)
 for i,ix in enumerate(np.array_split(d.index.values,10)):
  print('DATA'+str(i))
  print(d.loc[ix].to_csv(index=False,float_format='%.17g'))
  print('DONE'+str(i))
assert not d.key.isin(prior.key).any()
nearold=min(np.hypot((d.x-b.x)*111*np.cos(np.radians(b.y)),(d.y-b.y)*111).min() for b in prior.itertuples())
assert nearold>10
print('CHECK',d.key.nunique(),nearold)
assert d[['sat','base','fog','net']].notna().all().all()
d.to_csv('out/paired.csv',index=False)
main=(d.gap<=100)&(d.relief>=300)
from scipy.cluster.hierarchy import linkage,fcluster
from scipy.spatial.distance import squareform
assert d.groupby('key').size().eq(2).all() and not d.duplicated(['key','period']).any()
d['range']=d.area
for area,g in d[main&(d.period=='day')].groupby('area'):
 if len(g)<2:continue
 la,lo=np.radians(g.y.values),np.radians(g.x.values)
 dist=12742*np.arcsin(np.sqrt(np.sin((la[:,None]-la)/2)**2+np.cos(la[:,None])*np.cos(la)*np.sin((lo[:,None]-lo)/2)**2))
 labels=fcluster(linkage(squareform(dist,checks=False),method='complete'),125,criterion='distance')
 for key,label in zip(g.key,labels):d.loc[d.key==key,'range']=area+'_'+str(label)
rows=[]
pred=[]
for panel,keep,y in [('main',main,'fog'),('compact',main,'fog'),('strict',main&d.strict,'fog')]:
 for (area,p),g in d[keep].groupby(['range' if panel=='compact' else 'area','period']):
  if len(g)<3:continue
  v=g[y].values*100
  i,j=np.triu_indices(len(g),1)
  la,lo=np.radians(g.y.values),np.radians(g.x.values)
  dist=12742*np.arcsin(np.sqrt(np.sin((la[i]-la[j])/2)**2+np.cos(la[i])*np.cos(la[j])*np.sin((lo[i]-lo[j])/2)**2))
  ok=v[i]!=v[j]
  near=ok&(dist<=125)

  if panel=='main' and p=='day':print('GROUP',area,len(g),g.strict.sum(),(g.below_lowest_level_share>=.99999).sum(),round(np.median(dist)))
  g=g.copy()
  g['ranked']=g.base
  if p=='day':
   order=g.sort_values(['sat','key']).index
   g.loc[order,'ranked']=np.sort(g.base.values)
  else:assert np.array_equal(g.ranked,g.base)
  assert np.array_equal(np.sort(g.ranked),np.sort(g.base))
  assert abs(g.ranked.mean()-g.base.mean())<1e-12
  pred.append(g[['key','period','base','sat','ranked','fog','area']].assign(panel=panel,group=area))
  for k in ['base','ranked']:
   x=g[k].values*100
   wins=.5+.5*np.sign((x[i]-x[j])*(v[i]-v[j]))
   rho=spearmanr(x,v).statistic if np.ptp(v)>0 and np.ptp(x)>0 else np.nan
   rows.append([panel,p,area,k,len(g),np.std(x-v),rho,ok.sum(),wins[ok].sum(),near.sum(),wins[near].sum(),np.mean(abs(x-g.base.values*100))])
pp=pd.concat(pred)
pp.to_csv('out/predictions.csv',index=False)
print('MAXMEAN',pp.groupby(['panel','period','group']).apply(lambda g:abs(g.ranked.mean()-g.base.mean())).max())
s=pd.DataFrame(rows,columns='panel period area model n rmse rho pairs wins near nearwins shift'.split())
s.to_csv('out/scores.csv',index=False)

print('REGIONS')
print(s[s.panel.isin(['main','compact','strict'])].to_csv(index=False,float_format='%.9f'))
print('ENDREGIONS')
r=s.groupby(['panel','period','model']).agg({'area':'size','n':'sum','rmse':'mean','rho':'mean','pairs':'sum','wins':'sum','near':'sum','nearwins':'sum'}).reset_index()
print('SUMMARY')
print(r.to_csv(index=False,float_format='%.7f'))
print('ENDSUMMARY')
r.to_csv('out/summary.csv',index=False)
for (panel,p),g in s[s.panel.isin(['main','compact','strict'])].groupby(['panel','period']):
 b=g[g.model=='base'].set_index('area')
 a=g[g.model=='ranked'].set_index('area')
 diff=a[['rmse','rho']]-b[['rmse','rho']]
 print('BOTH',panel,p,diff[(diff.rmse<0)&(diff.rho>0)].index.tolist())
 for k in diff:
  x=diff[k].dropna()
  if len(x):
   groups=x.groupby(x.index.str.split('_').str[0]).agg(['sum','size'])
   pick=np.random.default_rng(77).integers(len(groups),size=(10000,len(groups)))
   sims=groups['sum'].values[pick].sum(1)/groups['size'].values[pick].sum(1)
   print('CI',panel,p,k,len(x),len(groups),x.mean(),np.quantile(sims,[.025,.975]))
   if p=='night':assert (x==0).all()

if Path('results/rank_summary.csv').exists():
 pd.testing.assert_frame_equal(pd.read_csv('results/rank_summary.csv'),r,atol=1e-6,rtol=1e-6)
 print('Verified all summary rows',len(r))
