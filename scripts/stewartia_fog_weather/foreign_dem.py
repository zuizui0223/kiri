from foreign_obs import *
from inputs_weather import fetch as get
def coords(s):
    r=candidates[s]
    return float(r['LON']),float(r['LAT'])
def tiles(s):
    x,y=coords(s)
    return [f'N{j:02}_00_{"E" if i>=0 else "W"}{abs(i):03}' for i in range(int(np.floor(x-.09)),int(np.floor(x+.09))+1) for j in range(int(y-.055),int(y+.055)+1)]
def safe(t):
    try:get(t)
    except Exception as e:print(t,e,flush=True)
if __name__=='__main__':
 ts=list(dict.fromkeys(t for s in ids for t in tiles(s)))
 print(len(ts),flush=True)
 with concurrent.futures.ThreadPoolExecutor(6) as pool:list(pool.map(safe,ts))
