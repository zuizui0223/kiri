"""RealFog v1.2 physical mountain transfer: frozen release, no map overwrite.

prepare -> era(part,n) -> score. Weather predictors are climatological,
sampled independently of photographic dates. See docs/REALFOG28_PHYSICAL_PLAN.md.
"""
import glob, hashlib, json, sys, time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import pandas as pd
from scipy.special import expit, logit

CAMS={60:"Yakushima",58:"Aso",59:"Kirishima",101:"Kuju",68:"Karasugasen",100:"Daisenji",
      99:"Hiruzen",93:"Hotaka",80:"Bandai",74:"Rausu",97:"Hiuchi",92:"Hiuchigatake",83:"Tateyama"}
GROUP={68:"Daisen-Hiruzen",100:"Daisen-Hiruzen",99:"Daisen-Hiruzen",93:"Northern-Alps",
       83:"Northern-Alps",97:"Hiuchi",92:"Hiuchigatake"}
TEST={83,97,92}
G12="6bff476cf0d16eff5d2312497b961084c8ffe6738164bc3e07bd660fa804a5e9"
ERA="gs://gcp-public-data-arco-era5/ar/full_37-1h-0p25deg-chunk-1.zarr-v3"
LEVELS=np.array([1000,975,950,925,900,875,850,800,750,700,650,600,550,500])
VARS={"z":"geopotential","t":"temperature","q":"specific_humidity",
      "cc":"fraction_of_cloud_cover","lw":"specific_cloud_liquid_water_content",
      "u":"u_component_of_wind","v":"v_component_of_wind","sp":"surface_pressure"}
BLOCKS={"cloud":["contact","base_gap","top_gap"],"transport":["ivt","flux_lift"],
        "terrain":["lift","rise"],"inversion":["inv","inv_near"]}
FEATURES=sum(BLOCKS.values(),[])
KEY=["cam","h","hr"]
def one(p):
    files=sorted(glob.glob(p,recursive=True))
    if len(files)!=1: raise RuntimeError((p,files))
    return files[0]
def sha(p):
    with open(p,"rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()
def log(p):return logit(np.clip(p,.005,.995))
def slots():
    # Two days per month-year; rotating hours, exactly 20 samples/month/hour.
    return [(pd.Timestamp(year=y,month=m,day=d,hour=h)-pd.Timedelta(hours=9),h,m)
            for y in range(1991,2021) for m in range(5,11)
            for j,d in enumerate([5,20]) for h in [9+3*((y+m+j)%3)]]
def prepare():
    import rasterio as rio
    import cloudline as c
    assert sha(one("zip/realfog-japan-v1.2.zip"))==G12
    M=pd.concat([pd.read_pickle(one(x)) for x in
      ["r14/**/ten.pkl","r25/**/new.pkl","r27/**/new.pkl"]],ignore_index=True)
    M=M[M.cam.isin(CAMS)].copy()
    M["t0"]=pd.to_datetime(M.t0);M["hr"]=M.t0.dt.hour;M["year"]=M.t0.dt.year
    M=M[M.t0.dt.month.between(5,10)&M.hr.isin([9,12,15])&M.seen.notna()]
    assert TEST<=set(M.cam) and M.seen.between(0,1).all()
    # Each image time gets equal weight within a band, not each image patch.
    D=M.groupby(KEY+["t0","year"],as_index=False).seen.mean()
    S=D.groupby(KEY,as_index=False).agg(seen=("seen","mean"),n=("t0","size"))
    S=S[S.n>=20].copy()
    G=pd.read_pickle(one("land/**/jp.pkl"));G=G[G.z>=600].reset_index(drop=True)
    kcols=[f"k{i}" for i in range(18)]
    assert G[kcols+["z","la","lo"]].notna().all().all()
    with rio.open(one("v12/**/*_fog_by_hour_may-oct.tif")) as f:
        assert f.count==8 and np.allclose(f.scales,1e-4)
        assert str(f.crs)=="EPSG:4326"
        H=f.read([4,5,6]);rows,cols=rio.transform.rowcol(f.transform,G.lo,G.la)
        rows,cols=np.asarray(rows),np.asarray(cols)
        assert (H[:,rows,cols]!=65535).all() and len(G)==344609
        B=H[:,rows,cols]*1e-4
    O=[]
    for n in sorted(S.cam.unique()):
        a,d,R=c.VIEW[n];y,x=c.POS[n]
        x+=d*np.sin(np.radians(a))/(111320*np.cos(np.radians(y)))
        y+=d*np.cos(np.radians(a))/111200
        dist=np.hypot((G.la-y)*111200,(G.lo-x)*111320*np.cos(np.radians(y)))
        q=np.flatnonzero(dist<=R)
        assert len(q)>0
        for h in sorted(S[S.cam==n].h.unique()):
            w=np.exp(-.5*((G.z.to_numpy()[q]-h)/50)**2)
            # Do not extrapolate an entirely unsupported elevation band.
            if w.sum()<1e-6 or np.min(abs(G.z.to_numpy()[q]-h))>100:continue
            w/=w.sum()
            zs=float(G.z.to_numpy()[q]@w)
            terrain=G[kcols].to_numpy()[q].T@w
            for hour in sorted(S[(S.cam==n)&(S.h==h)].hr):
                O.append(dict(cam=n,site=CAMS[n],region=GROUP.get(n,CAMS[n]),lat=y,lon=x,h=h,hr=hour,
                              z=zs,baseline=float(B[hour//3-3,q]@w),support=len(q),
                              effective_cells=1/np.sum(w*w),**dict(zip(kcols,terrain))))
    P=pd.DataFrame(O)
    A=S.merge(P,on=KEY,validate="1:1")
    assert TEST<=set(A.cam),A.groupby("cam").size()
    assert len(A)>100
    assert A.baseline.between(0,1).all()
    Path("prep").mkdir(exist_ok=True)
    P.to_csv("prep/geometry.csv",index=False)
    A[KEY+["seen","n"]].to_csv("prep/observed.csv",index=False)
    D.merge(P[KEY],on=KEY,validate="m:1").to_csv("prep/frames.csv",index=False)
    print("PREP",A.groupby(["site","region"]).agg(bands=("h","nunique"),groups=("h","size"),n=("n","sum")).to_string())
    print("ARCHIVE SHA",G12,"rows",len(A),"weather slots",len(slots()))

def profile_features(q,g):
    # Pressure levels are sorted by decreasing pressure (increasing height).
    sp=float(q["sp"])/100
    z=np.asarray(q["z"])/9.80665;T=np.asarray(q["t"]);Q=np.asarray(q["q"])
    u=np.asarray(q["u"]);v=np.asarray(q["v"])
    cc=np.asarray(q["cc"]);lw=np.asarray(q["lw"])
    ok=(LEVELS<=sp)&np.isfinite(z+T+Q+u+v+cc+lw)
    p,z,T,Q,u,v,cc,lw=[x[ok] for x in (LEVELS,z,T,Q,u,v,cc,lw)]
    if len(z)<4 or np.any(np.diff(z)<=0): raise ValueError("unsupported profile")
    height=float(g.z)
    # Layer interfaces are midpoints, not exact observed boundaries.
    edges=np.r_[z[0]-(z[1]-z[0])/2,(z[:-1]+z[1:])/2,z[-1]+(z[-1]-z[-2])/2]
    cloudy=(cc>=.20)&(lw>=1.e-5)
    ids=np.flatnonzero(np.diff(np.r_[False,cloudy,False].astype(int))!=0)
    layers=[(edges[a],edges[b]) for a,b in zip(ids[::2],ids[1::2])]
    contact=0.;base_gap=3.;top_gap=3.
    if layers:
        a,b=min(layers,key=lambda x:max(x[0]-height,height-x[1],0))
        contact=float(a<=height<=b)
        base_gap=min(3,max(0,a-height)/1000)
        top_gap=min(3,max(0,height-b)/1000)
    # Near-ground integrated water-vapour transport to 700 hPa.
    # Pressure integral of q * wind / g, surface-truncated, nearest-level
    # extension to coarse-grid surface pressure only.
    upper=min(1000,sp); pp=np.r_[upper,p[(p<upper)&(p>700)],700]
    if upper>700 and p.min()<=700:
        U=np.interp(pp,p[::-1],(Q*u)[::-1]);V=np.interp(pp,p[::-1],(Q*v)[::-1])
        iu=float(-np.trapezoid(U,pp*100)/9.80665);iv=float(-np.trapezoid(V,pp*100)/9.80665)
        ivt=np.hypot(iu,iv)
    else: raise ValueError("no 700 hPa transport support")
    uz=float(np.interp(height,z,u));vz=float(np.interp(height,z,v))
    sector=np.degrees(np.arctan2(-uz,-vz))%360/22.5
    k=int(np.floor(sector))%16;f=sector-np.floor(sector)
    sec=np.array([getattr(g,f"k{i}") for i in range(16)])
    rise=(height-((1-f)*sec[k]+f*sec[(k+1)%16]))/1000
    lift=uz*g.k16+vz*g.k17
    # Positive temperature gradient is a temperature inversion (not merely
    # stable potential-temperature stratification). Near the mountain height.
    dz=np.diff(z);dt=np.diff(T);mid=(z[:-1]+z[1:])/2
    nearby=(mid>=height-500)&(mid<=height+1000)
    inv=float(np.max(np.r_[0,(dt[nearby]/dz[nearby])*1000]))
    inv_near=float(np.any((dt>0)&nearby))
    return dict(contact=contact,base_gap=base_gap,top_gap=top_gap,ivt=ivt,
                flux_lift=ivt*max(0,lift),lift=lift,rise=rise,inv=inv,inv_near=inv_near)

def weather(part,n):
    import xarray as xr
    ds=xr.open_zarr(ERA,chunks=None,storage_options={"token":"anon"})
    G=pd.read_csv(one("prep/**/geometry.csv"))
    C=G.groupby("cam",sort=True)[["lat","lon"]].first()
    lat,lon=ds.latitude.values,ds.longitude.values
    ix=np.array([np.argmin(abs(lat-a)) for a in C.lat]);jx=np.array([np.argmin(abs(lon-a)) for a in C.lon])
    imin,imax,jmin,jmax=ix.min(),ix.max(),jx.min(),jx.max()
    bi=slice(imin,imax+1);bj=slice(jmin,jmax+1)
    lv=[list(ds.level.values).index(p) for p in LEVELS]
    mapidx={cam:(i-imin,j-jmin) for cam,i,j in zip(C.index,ix,jx)}
    def read(arg):
        ts,key=arg
        for attempt in range(4):
            try:
                a=ds[VARS[key]].sel(time=np.datetime64(ts)).isel(latitude=bi,longitude=bj)
                if key!="sp":a=a.isel(level=lv).transpose("level","latitude","longitude")
                else:a=a.transpose("latitude","longitude")
                return key,np.asarray(a.values,dtype=np.float32)
            except Exception as e:
                print("ERA retry",ts,key,attempt,str(e)[:150],flush=True)
                time.sleep(2**attempt)
        return key,None
    records=[];fail=[]
    T=slots()[part::n]
    with ThreadPoolExecutor(max_workers=4) as pool:
        for ts,hr,mon in T:
            D=dict(pool.map(read,[(ts,k) for k in VARS]))
            if any(v is None for v in D.values()):
                fail.append(str(ts));continue
            local=[]
            for g in G[G.hr==hr].itertuples(index=False):
                i,j=mapidx[g.cam]
                q={k:(a[i,j] if k=="sp" else a[:,i,j]) for k,a in D.items()}
                try: f=profile_features(q,g)
                except ValueError as e:
                    print("PROFILE GAP",ts,g.cam,g.h,str(e),flush=True);continue
                local.append(dict(cam=g.cam,h=g.h,hr=hr,mon=mon,t=str(ts),**f))
            records.extend(local)
            print("ERA complete",part,ts,"rows",len(local),"of",len(G[G.hr==hr]),flush=True)
    assert records,"no valid weather"
    Path("wx").mkdir(exist_ok=True)
    pd.DataFrame(records).to_csv(f"wx/part-{part:02d}.csv.gz",index=False)
    Path(f"wx/part-{part:02d}.json").write_text(json.dumps(dict(part=part,scheduled=len(T),failed=fail)))
    print("PART",part,"weather failures",len(fail),"of",len(T))

def weights(a):
    # Equal total weight per mountain region and per camera within region.
    n=a.groupby("region").cam.transform("nunique")
    size=a.groupby(["region","cam"]).cam.transform("size")
    return (1/n/size).to_numpy()
def predict(train,test,cols):
    from sklearn.linear_model import Ridge
    w=weights(train)
    target=log(train.seen.to_numpy())-log(train.baseline.to_numpy())
    if cols:
        x=train[cols].to_numpy(float);xt=test[cols].to_numpy(float)
        mu=np.average(x,axis=0,weights=w)
        sd=np.sqrt(np.average((x-mu)**2,axis=0,weights=w));sd=np.maximum(sd,1e-6)
        # Fixed shrinkage, conservative extrapolation; no holdout tuning.
        model=Ridge(alpha=4.0,fit_intercept=True)
        model.fit((x-mu)/sd,target,sample_weight=w)
        shift=model.predict(np.clip((xt-mu)/sd,-3,3))
    else:shift=np.full(len(test),np.average(target,weights=w))
    shift=np.clip(shift,-.5,.5)
    return expit(log(test.baseline.to_numpy())+shift)
def exclusion(train,test):
    # All sites in the same region, and 75 km geographic buffer.
    a=train[~train.region.isin(test.region.unique())].copy()
    d=np.hypot((a.lat.to_numpy()[:,None]-test.lat.to_numpy()[None,:])*111.2,
       (a.lon.to_numpy()[:,None]-test.lon.to_numpy()[None,:])*111.2*
       np.cos(np.radians((a.lat.to_numpy()[:,None]+test.lat.to_numpy()[None,:])/2)))
    return a[d.min(axis=1)>=75]
def variants():
    return {"uniform":[], "elevation":["z"],"physical":FEATURES,
       **{"minus_"+b:[f for f in FEATURES if f not in cols] for b,cols in BLOCKS.items()}}
def eval_fold(train,test,mode,fold):
    assert train.region.nunique()>=4,(fold,train.region.unique())
    assert not set(train.region)&set(test.region)
    out=test.copy();out["mode"]=mode;out["fold"]=fold
    out["training_regions"]=";".join(sorted(train.region.unique()))
    for name,cols in variants().items():out[name]=predict(train,test,cols)
    return out
def score():
    G=pd.read_csv(one("prep/**/geometry.csv"))
    A=pd.read_csv(one("prep/**/observed.csv"))
    paths=sorted(glob.glob("allwx/**/part-*.csv.gz",recursive=True))
    assert len(paths)==18,paths
    W=pd.concat([pd.read_csv(p) for p in paths],ignore_index=True)
    assert not W.duplicated(KEY+["t"]).any()
    counts=W.groupby(KEY+["mon"]).t.nunique()
    coverage=counts.reset_index(name="dates");coverage.to_csv("weather_coverage.csv",index=False)
    # 20 expected dates per month-hour. Keep only identical support for all
    # model arms; stop if any band-hour lacks adequate climatological coverage.
    good=counts.groupby(level=KEY).agg(["min","size"])
    assert len(good)==len(G) and (good["size"]==6).all() and (good["min"]>=16).all(),good
    X=W.groupby(KEY+["mon"])[FEATURES].mean().groupby(level=KEY).mean().reset_index()
    D=A.merge(G,on=KEY,validate="1:1").merge(X,on=KEY,validate="1:1")
    assert len(D)==len(A) and np.isfinite(D[FEATURES].to_numpy()).all()
    V=[]
    for group in sorted(D.region.unique()):
        test=D[D.region==group];train=exclusion(D,test)
        V.append(eval_fold(train,test,"group_cv",group))
    # Frozen prior-project holdout panel. Neither these rows nor nearby
    # mountains can fit or select parameters. Other fold results are diagnostic.
    test=D[D.cam.isin(TEST)].copy();train=exclusion(D,test)
    assert TEST<=set(test.cam)
    V.append(eval_fold(train,test,"fixed_holdout","Tateyama-Hiuchi-Hiuchigatake"))
    P=pd.concat(V,ignore_index=True)
    names=["baseline"]+list(variants())
    for k in names:P["e_"+k]=100*abs(P[k]-P.seen)
    er=["e_"+k for k in names]
    S=P.groupby(["mode","region","site"],as_index=False)[er].mean()
    R=S.groupby(["mode","region"],as_index=False)[er].mean()
    T=R.groupby("mode")[er].agg(["mean","max"])
    strict=S[S["mode"]=="fixed_holdout"].copy()
    q=strict.set_index("site")
    base=q.e_baseline.mean();new=q.e_physical.mean()
    checks=dict(mean_10pct=bool(new<=.9*base),
        majority=bool((q.e_physical<q.e_baseline).sum()>=2),
        tateyama_noninferior=bool(q.loc["Tateyama","e_physical"]<=q.loc["Tateyama","e_baseline"]+.1),
        worst_noninferior=bool(q.e_physical.max()<=q.e_baseline.max()+.1),
        better_than_simple=bool(new<min(q.e_uniform.mean(),q.e_elevation.mean())))
    # Per-camera-year descriptive sensitivity; no refit on heldout years.
    F=pd.read_csv(one("prep/**/frames.csv"))
    Y=F.groupby(KEY+["year"],as_index=False).agg(seen_year=("seen","mean"),n_year=("t0","size"))
    Y=P.merge(Y[Y.n_year>=10],on=KEY,validate="m:m")
    for k in names:Y["e_"+k]=100*abs(Y[k]-Y.seen_year)
    Path("results").mkdir(exist_ok=True)
    P.to_csv("results/predictions.csv",index=False);S.to_csv("results/site_scores.csv",index=False)
    R.to_csv("results/region_scores.csv",index=False);T.to_csv("results/aggregate.csv")
    Y.groupby(["mode","region","site","year"],as_index=False)[er].mean().to_csv("results/year_sensitivity.csv",index=False)
    D.to_csv("results/features.csv",index=False);coverage.to_csv("results/weather_coverage.csv",index=False)
    decision=dict(baseline_release_sha256=G12,holdout_sites=sorted(q.index.tolist()),
      holdout_baseline_mae_pp=float(base),holdout_physical_mae_pp=float(new),
      train_regions=sorted(train.region.unique().tolist()),checks=checks,pass_all=all(checks.values()),
      scope="exploratory transfer of climatological frequency; independent of new fit but previously inspected cameras")
    Path("results/decision.json").write_text(json.dumps(decision,indent=2))
    print("SCORES",S.round(3).to_string(index=False));print("AGG",T.round(3).to_string())
    print("DECISION",json.dumps(decision,indent=2))
def selftest():
    from types import SimpleNamespace
    assert len(slots())==360
    S=pd.DataFrame(slots(),columns=["time","hr","mon"])
    assert (S.groupby(["mon","hr"]).size()==20).all()
    z=np.linspace(0,5500,len(LEVELS));T=288-z*.006;T[5:7]+=5
    q=dict(z=z*9.80665,t=T,q=np.full(len(z),.006),u=np.full(len(z),8.),v=np.full(len(z),3.),
           cc=np.r_[np.zeros(3),np.ones(4),np.zeros(7)],lw=np.r_[np.zeros(3),np.full(4,.0001),np.zeros(7)],sp=101000)
    g=SimpleNamespace(z=2000,**{f"k{i}":(1000. if i<16 else .01) for i in range(18)})
    f=profile_features(q,g)
    assert f["contact"]==1 and f["ivt"]>0 and f["inv"]>0 and f["rise"]==1
    # Clear/cloud-free profile has no false contact.
    f2=profile_features(dict(q,cc=np.zeros(len(z)),lw=np.zeros(len(z))),g)
    assert f2["contact"]==0 and f2["base_gap"]==3 and f2["top_gap"]==3
    rows=[]
    for i in range(7):
        for j in range(3):
            rows.append(dict(cam=i,region=str(i),lat=30+2*i,lon=137.,z=1000+j*100,baseline=.2,
                seen=.2+.02*i,**{k:float(i+j) for k in FEATURES}))
    d=pd.DataFrame(rows);a=exclusion(d,d[d.cam==6])
    e=eval_fold(a,d[d.cam==6],"test","6")
    assert len(e)==3 and e.physical.between(0,1).all() and "6" not in e.training_regions.iloc[0].split(";")
    print("SELFTEST OK")
if __name__=="__main__":
    a=sys.argv[1]
    if a=="prepare":prepare()
    elif a=="weather":weather(int(sys.argv[2]),int(sys.argv[3]))
    elif a=="score":score()
    elif a=="selftest":selftest()
    else:raise ValueError(a)
