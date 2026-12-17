from international import target
from stations import fetch,concurrent
from reports import read
import pickle
if __name__=='__main__':
 with concurrent.futures.ThreadPoolExecutor(5) as pool:list(pool.map(fetch,[(s,2017) for s in target]))
 b={s:a for s in target if (a:=read(s,2017)) is not None}
 print(len(b))
 pickle.dump(b,open('y2017.pkl','wb'))
