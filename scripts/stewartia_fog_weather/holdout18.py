from stations import fetch,concurrent
from reports import read
from learn import load,pickle
ids=sorted(load('terrain_wind'))
with concurrent.futures.ThreadPoolExecutor(6) as pool:
 list(pool.map(fetch,[(s,2018) for s in ids]))
d={s:r for s in ids if (r:=read(s,2018)) is not None}
print(len(d))
pickle.dump(d,open('y2018.pkl','wb'))
