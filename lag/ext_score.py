from pathlib import Path
source=Path('lag/annual_hier.py').read_text()
exec(source.split('models=')[0])
exec('def stats('+source.split('def stats(')[1].split('def boot')[0])
out=Path('ext_out')
train=d[d.year==2023]
a=pd.concat([station(train[train.region!=h],train[train.region==h]) for h in sorted(train.region.unique())],ignore_index=True)
assert len(a)==47
ref=pd.read_csv(out/'screen.csv',dtype={'STATION':str}).drop(columns=['times','z','v3','relief'])
d=pd.read_csv(out/'weather.csv.gz',dtype={'STATION':str})
coords=pd.read_csv("lag/ext_train_coords.csv",dtype={"STATION":str})
assert set(coords.STATION)==set(train.STATION)
from sklearn.metrics.pairwise import haversine_distances
ref["km"]=6371*haversine_distances(np.radians(ref[["lat","lon"]]),np.radians(coords[["lat","lon"]])).min(1)
ref=ref[ref.km>=100]
d=d[d.STATION.isin(ref.STATION)]
assert not set(d.STATION)&set(train.STATION) and d.year.eq(2024).all()
exec(source[source.index("d['rise']"):source.index('from scipy.stats import rankdata')])
b=station(train,d)
b=b[b.nc>=24].copy()
b=pd.concat([b,pd.read_csv('lag/ozark_ext.csv',dtype={'STATION':str}).query('year==2024')],ignore_index=True)
assert b.STATION.is_unique and not set(b.STATION)&set(train.STATION)
b['ridge']=solve(a,b,F,10,False)
sc=StandardScaler().fit(a[F])
b['raw']=Ridge(alpha=10).fit(sc.transform(a[F]),a.matched).predict(sc.transform(b[F]))
assert np.allclose(b.raw.clip(0,1),b.ridge)
b['mount']=(b.relief>=500)&((b.dem-b.z).abs()<=100)
b.to_csv(out/'sites.csv',index=False)
rows=[]
for tag,sub in [('mount',b[b.mount]),('complete',b[b.mount&(b.nc==36)]),('all',b[b.region!='Ozark']),('low',b[b.region=='Ozark'])]:
 for r,g in sub.groupby('region'):
  if len(g)<3:continue
  for k in ['equal','ridge']:
   rows.append([tag,r,k,len(g),g.known.sum(),g.matched.mean(),g[k].mean(),*stats(g.matched.values,g[k].values)])
m=pd.DataFrame(rows,columns='set region model n reports obs pred rho pair localMAE MAE meanError'.split())
m.to_csv(out/'regions.csv',index=False)
print(m.to_string(index=False))
rng=np.random.default_rng(1218)
rows=[]
for tag,t in m.groupby('set'):
 for metric in ['rho','pair','localMAE','MAE']:
  u=t.pivot(index='region',columns='model',values=metric).dropna()
  if not len(u):continue
  diff=u.ridge-u.equal
  ci=np.quantile(rng.choice(diff,(10000,len(diff))).mean(1),[.025,.975]) if len(diff)>1 else [np.nan]*2
  rows.append([tag,metric,len(u),u.equal.mean(),u.ridge.mean(),diff.mean(),*ci])
pd.DataFrame(rows,columns='set metric regions equal ridge delta lo hi'.split()).to_csv(out/'summary.csv',index=False)
diag=[]
for r,g in b[b.mount].groupby('region'):
 if len(g)<3:continue
 diag.append([r,len(g),int((g.ridge==0).sum()),int((g.matched==0).sum()),*stats(g.matched.values,g.raw.values)[:2],g.km.min()])
pd.DataFrame(diag,columns='region n zeros observedZeros rawRho rawPair minKm'.split()).to_csv(out/'diagnosis.csv',index=False)
