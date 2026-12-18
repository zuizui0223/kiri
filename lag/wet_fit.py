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
prev=pd.read_csv('lag/split_sites.csv',dtype={'STATION':str})
b['oldkm']=6371*haversine_distances(np.radians(b[['lat','lon']]),np.radians(prev[['lat','lon']])).min(1)
b=b[(b.oldkm>=100)&(b.relief>=500)].copy()
assert not set(b.STATION)&set(prev.STATION)
b.to_csv(out/'eligible.csv',index=False)
b=b.groupby('region').filter(lambda g:len(g)>=3).copy()
sc=StandardScaler().fit(a[F])
b['linear']=Ridge(alpha=10).fit(sc.transform(a[F]),a.matched).predict(sc.transform(b[F]))
b['panel']='new';prev['panel']='prior'
b=pd.concat([b,prev[b.columns.drop('oldkm').intersection(prev.columns)]],ignore_index=True)
b.to_csv(out/'panel.csv',index=False)
