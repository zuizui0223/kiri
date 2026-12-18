from summer_obs import *
import json,time
extra=[2023,2024,2013,2014]
sites=[s for k,s in enumerate(S) if k not in (22,23,24)]
def obs():
 jobs=[(s,y) for y in extra for s in sites]
 with concurrent.futures.ThreadPoolExecutor(8) as pool:list(pool.map(fetch,jobs))
 with ProcessPoolExecutor(4) as pool:
    d={s+'_'+str(y):v for s,y,v in pool.map(read_jja,[j for j in jobs if Path(f'{j[0]}_{j[1]}.csv').exists()])}
 np.savez_compressed('hours_extra.npz',**d)
 for y in extra:
    z=[v for k,v in d.items() if k.endswith(str(y))]
    print(y,len(z),sum(len(v) for v in z),sum(v[:,5].sum() for v in z))
if __name__=='__main__':obs()
