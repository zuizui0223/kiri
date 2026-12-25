"""New 2024–2025 Landsat climatology, May–October. Only dates/reference data from that period.
Old reference is used solely for forest, elevation and long-term clear-sky S2 mask.
No Landsat data are used to train, pick or tune a model."""
import sys,glob,os
from pathlib import Path
import numpy as np
import pandas as pd
import fine_japan as fj
import fine100 as f

def scenes(key,src):
    assert src=="ls"
    _,w,s,e,n=f.RG[key];R={}
    for y in (2024,2025):
        fs=f.stac("https://planetarycomputer.microsoft.com/api/stac/v1/search",
            dict(collections=["landsat-c2-l2"],bbox=[w,s,e,n],
                 datetime=f"{y}-04-01T00:00:00Z/{y}-11-30T23:59:59Z",
                 limit=200,query={"platform":{"in":["landsat-8","landsat-9"]}}))
        for x in fs:
            a,p=x["assets"],x["properties"]
            if "red" not in a or "swir16" not in a:continue
            q=[]
            for b in ("red","swir16"):
                rb=(a[b].get("raster:bands") or [{}])[0]
                q.append((a[b]["href"],rb.get("scale",2.75e-5),rb.get("offset",-.2)))
            R.setdefault(p["datetime"][:10],{})[x["id"]]=q
    return R

def main(key):
    os.environ.update(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR",GDAL_HTTP_MAX_RETRY="4",GDAL_HTTP_RETRY_DELAY="3",VSI_CACHE="TRUE",GDAL_CACHEMAX="1024")
    f.scenes=scenes
    A,T=f.stack(key,"ls")
    assert len(T)>=30,(key,len(T))
    ls,clr,n=f.freq(A,T,np.ones(len(T),bool))
    p=glob.glob(f"meta/**/f_{key}.npz",recursive=True); assert len(p)==1,p
    with np.load(p[0]) as q:
        O={k:q[k] for k in ("tree","t_z","s2_clr")}
    O.update(ls=ls,ls_clr=clr,ls_n=n)
    O["dates"]=np.array(T.strftime("%Y-%m-%d"),dtype="U10")
    Path("f").mkdir(exist_ok=True);np.savez_compressed(f"f/f_{key}.npz",**O)
    print("OUT",key,"days",len(T),"valid",int(np.isfinite(ls).sum()),"forest_valid",int((np.isfinite(ls)&(O["tree"]>=.8)&(clr<.08)).sum()),flush=True)
if __name__=="__main__":main(sys.argv[1])
