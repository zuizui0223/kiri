import numpy as np,pandas as pd,itertools
from scipy.stats import spearmanr
r=pd.read_csv('traits/screen.csv')
ref=pd.read_csv('season/results.csv').query("region=='Kyushu' and scenario=='peak'")
check=r.merge(ref,left_on='taxon',right_on='taxon')
assert len(check)==7 and np.allclose(check.peak,check.total_pct,atol=1e-5)
d=pd.read_csv('points.csv.gz').query("region=='Kyushu' and quality!='coarse'")
q=pd.read_csv('season/env.csv.gz').query("region=='Kyushu'")
a=d[(d.target==1)&d.unit.isin(q.unit)].merge(pd.read_csv('names.csv.gz')[['key','scientificName','acceptedScientificName']],on='key',how='left',validate='one_to_one')
assert a.scientificName.notna().all()
a.groupby(['species','scientificName','acceptedScientificName'],dropna=False).agg(records=('key','size'),grids=('unit','nunique'),precision=('coordinateUncertaintyInMeters','count')).to_csv('traits/audit.csv')
hyb=set(a[a.scientificName.str.contains('×')].species)
print(hyb)
rows=[]
for label,b in [('all',r),('minus_two',r[~r.taxon.isin(hyb)]),('other_families',r[r.family!='Hymenophyllaceae']),*list(r.groupby('family'))]:
 scores=b[['peak']+['shift'+str(i) for i in range(1,12)]]
 rows.append([label,len(b),sum(b.peak>0),sum(b['rank']==1),sum(b.vs_annual>0),b.peak.median(),b.vs_shifts.median(),b.peak.mean(),int(scores.mean().rank(ascending=False).iloc[0])])
s=pd.DataFrame(rows,columns='panel n positive peak_best beat_annual median_gain median_vs_shifts mean_gain mean_rank'.split())
s.to_csv('traits/groups.csv',index=False);print(s.to_string(index=False))
rows=[]
for minimum in [10,20,30]:
 b=r[(r.outside_cells>=minimum)&~r.taxon.isin(hyb)].copy()
 for x in ['outside_median','outside_q90']:
  for y in ['peak','vs_shifts','interaction']:
   rx,ry=b[x].rank(),b[y].rank()
   z=pd.get_dummies(b.family,dtype=float).values
   z=np.c_[z,np.log(b.cases),np.log(b.outside_cells)]
   def resid(a):return a-z@np.linalg.lstsq(z,a,rcond=None)[0]
   rows.append([minimum,len(b),x,y,spearmanr(rx,ry).statistic,np.corrcoef(resid(rx),resid(ry))[0,1]])
u=pd.DataFrame(rows,columns='min_cells n proxy metric rho partial_rho'.split());u.to_csv('traits/niche.csv',index=False);print(u[u.min_cells==20].round(3))
b=r.merge(pd.read_csv('traits/habitat.csv'),on='taxon');assert len(b)==11
rows=[]
for k in ['peak','vs_shifts','interaction']:
 x=b[k].values;j=b.substrate.eq('bark_rock').values
 diff=lambda mask:np.median(x[mask])-np.median(x[~mask])
 perm=[diff(np.isin(np.arange(len(b)),i)) for i in itertools.combinations(range(len(b)),sum(j))]
 rows.append([k,np.median(x[j]),np.median(x[~j]),diff(j),np.mean(np.abs(perm)>=abs(diff(j))-1e-12)])
v=pd.DataFrame(rows,columns='metric bark_rock forest_floor difference p_descriptive'.split());v.to_csv('traits/habitat_test.csv',index=False);print(v)
