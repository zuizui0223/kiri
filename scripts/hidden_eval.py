import pandas as pd,numpy as np,rasterio
from pathlib import Path
from scipy.stats import spearmanr
from sklearn.metrics import brier_score_loss,average_precision_score
out=Path("results");out.mkdir(exist_ok=True)
loc=pd.read_csv("pred/grid.csv").set_index("station")
with rasterio.open("v12/kiri_slope_cloud_500m.tif") as src:
    a=np.array(list(src.sample(zip(loc.lon,loc.lat),indexes=[1,8,16])),float)
    a[a==65535]=np.nan
    loc[["released","released1030","conditional"]]=a*.0001
def rho(a,b):
    return spearmanr(a,b).statistic if min(a.nunique(),b.nunique())>1 else np.nan
rows=[];ranks=[];bs=[];prob=[];frames=[]
rng=np.random.default_rng(1226)
def evaluate(label,year,s,models,base,ref="truth",minimum=5):
    s=s.dropna(subset=[ref]+models).copy()
    if len(s)<3:return
    frames.append(s.assign(test=label,year=year).reset_index())
    rs=[]
    for area,t in s.groupby("area"):
        if len(t)<minimum: continue
        rec={k:rho(t[ref],t[k]) for k in models}
        ranks.append(dict(test=label,year=year,area=area,n=len(t),**rec))
        rs.append(rec)
    r=pd.DataFrame(rs,columns=models).dropna()
    for k in models:
        rows.append([label,year,k,len(s),len(r),s[ref].mean(),s[k].mean(),100*(s[k]-s[ref]).abs().mean(),rho(s[ref],s[k]),r[k].mean()])
    for k in models:
        if k==base:continue
        for key,v in [("MAE_pp",(100*((s[k]-s[ref]).abs()-(s[base]-s[ref]).abs())).groupby(s.area).agg(["sum","count"])),("rho",r[k]-r[base])]:
            if len(v)<2:continue
            ix=rng.integers(len(v),size=(3000,len(v)))
            if key=="rho":
                delta=v.mean();boot=v.to_numpy()[ix].mean(1)
            else:
                delta=v["sum"].sum()/v["count"].sum()
                boot=v["sum"].to_numpy()[ix].sum(1)/v["count"].to_numpy()[ix].sum(1)
            bs.append([label,year,k,base,key,delta,*np.quantile(boot,[.025,.975])])
g=pd.read_csv("pred/airport.csv.gz")
for yr,d in g.groupby("yr"):
    e=d[d.hidden==1]
    for k in ["baseline","climate","tree","omit_profile","omit_base","omit_terrain"]:
        prob.append([yr,k,len(e),e.station.nunique(),e.low.mean(),e[k].mean(),brier_score_loss(e.low,e[k]),average_precision_score(e.low,e[k])])
    for label,t in [("airport",d),("obscured",e)]:
        m=["baseline","tree","omit_profile","omit_base","omit_terrain"]
        st=t.groupby("station")[["low","ceiling","hidden"]+m].mean().rename(columns={"low":"truth"}).join(loc[["area","released","conditional"]])
        st=st.loc[t.groupby("station").size()>=30]
        evaluate(label,yr,st,m,"baseline",minimum=3)
        if label=="airport":
            evaluate("airport_release",yr,st,m[:2]+["released","conditional"],"released",minimum=3)
            evaluate("airport_ceiling",yr,st,m[:2],"baseline",ref="ceiling",minimum=3)
d=pd.read_csv("pred/mountain.csv.gz",parse_dates=["utc"])
d["yr"]=d.utc.dt.year
for yr,t in d[(d.hidden==0)&d.fake.notna()].groupby("yr"):
    t=t.copy()
    t["zero"]=np.where(t.fake==1,0,t.baseline)
    t["filled"]=np.where(t.fake==1,t.sat_p,t.baseline)
    t["visible"]=t.baseline.where(t.fake==0)
    st=t.groupby("station")[["baseline","fake","zero","filled","visible"]].mean().rename(columns={"baseline":"truth"}).join(loc[["area"]])
    st=st.loc[t.groupby("station").size()>=30]
    evaluate("artificial",yr,st,["zero","visible","filled"],"zero")
assert {x[1] for x in rows if x[0]=="artificial"}=={2024,2025}
# Landsat is a spatial proxy, not truth for what is underneath an opaque cloud.
RG={"yakushima": ("屋久島", 130.36, 30.21, 130.70, 30.47), "kyushu": ("九州山地", 131.0, 32.35, 131.4, 32.70), "ishizuchi": ("石鎚", 133.0, 33.62, 133.4, 33.92), "tsurugi": ("剣山", 133.9, 33.7, 134.25, 34.0), "odai": ("大台ヶ原", 135.9, 34.0, 136.25, 34.35),
      "hakusan": ("白山", 136.6, 36.0, 136.95, 36.3), "kitaalps": ("北アルプス", 137.5, 36.2, 137.85, 36.65), "minamialps": ("南アルプス", 138.05, 35.45, 138.4, 35.85), "nikko": ("日光", 139.3, 36.6, 139.7, 36.95), "iide": ("飯豊・朝日", 139.65, 37.8, 140.0, 38.3),
      "hayachine": ("早池峰", 141.3, 39.4, 141.65, 39.7), "hidaka": ("日高", 142.5, 42.55, 142.9, 42.95), "daisetsu": ("大雪山", 142.65, 43.4, 143.05, 43.8)}
RG.update({"tanzawa": ("丹沢", 139.0, 35.35, 139.35, 35.6), "yatsugatake": ("八ヶ岳", 138.2, 35.85, 138.5, 36.15), "hikosan": ("英彦山", 130.8, 33.35, 131.1, 33.6), "hachimantai": ("八幡平・岩手山", 140.7, 39.75, 141.05, 40.05)})
land=pd.Series(np.nan,index=loc.index)
for key,(_,west,south,east,north) in RG.items():
    x=np.load(next(Path("ls").rglob("f_"+key+".npz")))
    ls=x["ls"];h,w=ls.shape
    valid=(x["tree"]>=.8)&(x["ls_clr"]<.08)&(x["s2_clr"]<.08)&np.isfinite(ls)&(x["t_z"]>=200)
    def agg(a):return a.reshape(h//5,5,w//5,5).sum((1,3))
    cnt=agg(valid);y=agg(np.where(valid,ls,0))/np.maximum(1,cnt)
    y[cnt<13]=np.nan
    i=np.floor((north-loc.lat)/.005).astype(int);j=np.floor((loc.lon-west)/.005).astype(int)
    sel=(i>=0)&(i<h//5)&(j>=0)&(j<w//5)&(loc.panel=="slope")
    land.loc[sel]=y[i[sel],j[sel]]
h=d[d.utc.dt.hour==1].copy()
h["visible"]=h.baseline.where(h.hidden==0)
h["month"]=h.utc.dt.month
m=["baseline","visible","ground_completed","sat_completed"]
st=h.groupby(["station","month"])[m].mean().dropna()
st=st.groupby(level=0).filter(lambda t:len(t)==6).groupby(level=0).mean().join(loc[["area","released1030"]])
st["truth"]=land
evaluate("landsat",0,st,m+["released1030"],"released1030")
pd.concat(frames,ignore_index=True).to_csv(out/"station_metrics.csv",index=False)
pd.DataFrame(ranks).to_csv(out/"area_ranks.csv",index=False)
for key,data,cols in [("metrics",rows,"test year model n areas observed predicted MAE_pp rho macro_rho"),("bootstrap",bs,"test year model base metric delta lo hi"),("hidden",prob,"year model reports stations observed predicted Brier AP")]:
    a=pd.DataFrame(data,columns=cols.split());a.to_csv(out/(key+".csv"),index=False)
    if key!="bootstrap":print(a.to_string(index=False))
