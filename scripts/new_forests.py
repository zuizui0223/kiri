"""New forest panels outside fine100, fine_japan, holdout12 and factorial grids."""
from pathlib import Path
import os,sys
import numpy as np,pandas as pd
import fine100 as f
from holdout12 import H12
regions={
 'shiretoko':('知床',144.95,43.95,145.25,44.20),
 'akan':('阿寒',143.85,43.30,144.20,43.55),
 'yotei':('羊蹄',140.65,42.70,141.,42.95),
 'chokai':('鳥海',139.85,38.95,140.20,39.20),
 'sado':('大佐渡',138.20,38.,138.50,38.30),
 'amagi':('天城',138.85,34.75,139.10,34.95),
 'kongo':('金剛・葛城',135.55,34.35,135.85,34.60),
 'unzen':('雲仙',130.15,32.65,130.40,32.90)}
def register():
    for _,w,s,e,n in regions.values():
        for o,(_,a,b,c,d) in f.RG.items():
            assert e<=a or c<=w or n<=b or d<=s,o
    f.RG.update(regions)
if __name__=='__main__':
    register()
    key=sys.argv[1]
    os.environ.update(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR",GDAL_HTTP_MAX_RETRY="3",GDAL_HTTP_RETRY_DELAY="2",VSI_CACHE="TRUE")
    tree=f.trees(key)
    A,T=f.stack(key,'ls')
    assert len(T)>=50
    ls,clr,n=f.freq(A,T,np.ones(len(T),bool))
    ok=(tree>=.8)&(clr<.08)&np.isfinite(ls)
    def blocks(a):
        h,w=a.shape
        return a.reshape(h//5,5,w//5,5).sum((1,3))
    count=blocks(ok)
    i,j=np.where(count>=15)
    def avg(a):return blocks(np.where(ok,a,0))[i,j]/count[i,j]
    _,w,_,_,north=regions[key]
    x=pd.DataFrame(dict(area=key,lat=north-.005*(i+.5),lon=w+.005*(j+.5),proxy=avg(ls),days=avg(n),pixels=count[i,j]))
    print(key,len(x),x.days.median())
    Path("obs").mkdir(exist_ok=True)
    x.to_csv("obs/"+key+".csv",index=False)
