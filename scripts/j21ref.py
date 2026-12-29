"""Independent Landsat 8/9 assessment windows, defined before extracting labels."""
import os,sys,numpy as np,pandas as pd
from pathlib import Path
import winter100 as w,landsat57 as l
f=w.f
AREAS={"kitami":[143.3,43.8],"sobetsu":[140.85,42.55],"iwaki":[140.2,40.55],"kitakami":[141.3,38.85],"zahir":[140.35,38.05],"yamizo":[140.2,36.75],"boso":[139.95,35.05],"okutama":[139.05,35.65],"mikawa":[137.4,34.95],"yoro":[136.45,35.3],"rokko":[135.1,34.7],"kumano":[135.55,33.65],"kibi":[133.65,34.75],"takanawa":[132.8,33.85],"muroto":[134,33.35],"yanbaru":[128.1,26.6],"iriomote":[123.72,24.26]}
def bounds(k):
    x,y=AREAS[k]
    return [x,y,round(x+.2,3),round(y+.15,3)]
def extract(k):
    os.environ.update(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR",GDAL_HTTP_MAX_RETRY="3",GDAL_HTTP_RETRY_DELAY="2",GDAL_CACHEMAX="512")
    bb=bounds(k); x,y,e,n=bb
    for old,(_,a,b,c,d) in {**w.md.AR,**w.wf.AR}.items():
        assert e<=a or c<=x or n<=b or d<=y,(k,old)
    f.RG[k]=(k,*bb)
    H,W,tr=f.grid(k)
    R=w.wf.scenes(bb,"ls")
    for plat in ['landsat-8','landsat-9']:
        for date,r in l.scenes(bb,plat,2013 if plat=='landsat-8' else 2021,2026).items():
            R.setdefault(date,{}).update(r)
    A,Q,T=l.stack((H,W),tr,R,True,k)
    assert len(T)>100
    data={}
    for s,ms in [('summer',range(5,11)),('winter',[11,12,1,2,3,4])]:
        w.wf.MS=ms
        zz,clr,count,snow=w.wf.freq(A,T,np.ones(len(T),bool))
        cf,nq=w.wf.qfreq(Q,T,np.ones(len(T),bool))
        for name,val in zip(['red','cf','count','snow','nq'],[zz,cf,count,snow,nq]):
            data[s+'_'+name]=val
        print(k,s,len(T),np.nanmean(zz),np.nanmean(cf),np.nanmedian(count))
    Path("ref").mkdir(exist_ok=True)
    np.savez_compressed('ref/'+k+'.npz',**data)
if __name__=='__main__':extract(sys.argv[1])
