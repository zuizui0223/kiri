from reports import *
sites=sorted(set.union(*(set(pickle.load(open(f'y{y}.pkl','rb'))) for y in [2012,2016,2019])))
with concurrent.futures.ThreadPoolExecutor(10) as pool:
 list(pool.map(fetch,[(s,2021) for s in sites]))
print(len(sites),sum(Path(f'{s}_2021.csv').exists() for s in sites))
A={s:v for s in sites if (v:=read(s,2021)) is not None}
print(len(A),np.sum(list(A.values()),axis=(0,1)))
pickle.dump(A,open('y2021.pkl','wb'))
