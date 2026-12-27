"""New forest panels outside fine100, fine_japan, holdout12 and factorial grids."""
from pathlib import Path
import os,sys
import numpy as np,pandas as pd
import fine100 as f
from holdout12 import H12
from new_forests import register as previous
regions={
 'kariba':('狩場山',139.84,42.52,140.04,42.68),
 'moriyoshi':('森吉山',140.44,39.89,140.64,40.05),
 'nasu':('那須岳',139.88,37.05,140.08,37.21),
 'tsukuba':('筑波山',140.04,36.16,140.24,36.32),
 'ibuki':('伊吹山',136.30,35.35,136.50,35.51),
 'sanbe':('三瓶山',132.52,35.06,132.72,35.22),
 'tara':('多良岳',130.00,32.93,130.20,33.09),
 'osumi':('高隈山',130.72,31.40,130.92,31.56)}
def register():
    previous()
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
