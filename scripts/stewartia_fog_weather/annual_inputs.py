from era_inputs import *
from reports import read
if __name__=='__main__':
 with concurrent.futures.ThreadPoolExecutor(6) as pool:
    list(pool.map(fetch,[(s,y) for y in (2023,2022) for s in high+low]))
 for y in [2022,2023]:
    rows={s:a for s in common if (a:=read(s,y)) is not None}
    print(y,len(rows),len(set(rows)&set(high)),np.sum(list(rows.values()),axis=(0,1)))
    pickle.dump(rows,open(f'y{y}.pkl','wb'))
