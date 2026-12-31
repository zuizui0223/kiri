"""RF33 all-day 2019 Oyama, season-conditioned physical transfer.
Read-only v1.2. Two frozen target protocols: camera-only and Oyama development.
"""
import glob,json,sys,time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.linear_model import Ridge
import rf28_physical_transfer as r
import rf30_protected_gate as p
import rf31_subgrid_cloud as a
import rf32_observed_period as b
import realfog as core

OUT=Path("rf33");OUT.mkdir(exist_ok=True)
HOURS=list(range(0,24,3))
LOOK=3 # previous three 3-hour ERA samples; duration proxy capped 9 h
GEO=["z_native","dz","subgrid_sd"]
BLOCKS={"persistence":["contact","base_gap","top_gap","contact_delta","persistence_h","full_cell_contact","full_cell_persistence_h"],
        "radiation":["night_lw_loss","night_moist_cooling"],
        "inversion":["inv_strength","inv_occurrence"],
        "transport":["ivt700","qwind_native"]}
PHYS=sum(BLOCKS.values(),[])
SEAS=["season_sin","season_cos","night"]
INTER={"persistence":["persist_cold","persist_night"],"radiation":["cooling_cold"],
       "inversion":["inv_cold","inv_night"],"transport":["transport_cold","transport_contact"]}
INT=sum(INTER.values(),[])
FEATS=PHYS+SEAS+INT
VARS={**core.SL,**core.PL,"u":r.VARS["u"],"v":r.VARS["v"],"lw_net":"surface_net_thermal_radiation"}
PRESS=set(core.PL)|{"u","v"}
CLOUD={"z","cc","lw","sp"}
def schedule():
    # Exact calendar-day exposure for Oyama; for Akagi two entire sampled days
    # per month, in each published annual survey window. Equal weekday-hour grid.
    rows=[]
    A=pd.DataFrame(a.AKAGI_YEARS,columns=["year","start","end","total_h","total_min","fog_h","fog_min"])
    A["total_hours"]=A.total_h+A.total_min/60;A["fog_hours"]=A.fog_h+A.fog_min/60
    def emit(site,days,w):
        for d in days:
            for h in HOURS:
                jst=d+pd.Timedelta(hours=h)
                rows.append(dict(site=site,year=d.year,month=d.month,quarter=(d.month-1)//3+1,hour=h,
                    t=(jst-pd.Timedelta(hours=9)).isoformat(),weight=w/8))
    emit("Tanzawa_Oyama",pd.date_range("2019-01-01","2019-12-31"),1/365)
    for x in A.itertuples():
        ds=pd.date_range(f"{x.year}-{x.start}",f"{x.year}-{x.end}")
        for m in sorted(set(ds.month)):
            d=ds[ds.month==m];nn=len(d);k=(x.year*7+m*11)%nn
            idx=[k] if nn==1 else [k,(k+min(17,nn-1))%nn]
            emit("Akagi",d[idx],x.total_hours*nn/len(ds)/len(idx))
    S=pd.DataFrame(rows);assert not S.duplicated(["site","t"]).any()
    assert len(S[S.site=="Tanzawa_Oyama"])==365*8
    assert np.isclose(S.query("site=='Akagi'").weight.sum(),A.total_hours.sum())
    return S,A
def prep():
    # Verify BOTH exact release zips and all uncorrected pixels identically as RF31/32.
    G,_,_,method=p.mapdata()
    F=pd.read_csv(r.one("rf31input/**/features.csv"))
    H=pd.read_csv(r.one("rf31geom/**/height_histograms.csv.gz"))
    Q=pd.read_csv(r.one("rf32prep/**/geometry.csv"))
    native=pd.read_csv(r.one("rf31geom/**/native_dem_samples.csv.gz"))
    # Recover distribution of native heights across each contributing 500 m
    # cell, with the same RF31 elevation-band weights on contributing cells.
    import cloudline as cl
    native["height_bin"]=25*np.round(native.height/25)
    for cam,group in F[F.kind=="camera"].groupby("cam"):
        f=group.iloc[0]
        ids=np.flatnonzero(np.hypot((G.la-f.lat)*111200,(G.lo-f.lon)*111320*np.cos(np.radians(f.lat)))<=cl.VIEW[cam][2])
        N=native[native.cell.isin(ids)].copy()
        for h in group.h.unique():
            band=N[abs(N.height-h)<=100].copy()
            assert len(band)>=3
            band["bandw"]=np.exp(-.5*((band.height-h)/50)**2)
            weights=band.groupby("cell").bandw.sum()
            cells=N[N.cell.isin(weights.index)].copy()
            cells["w"]=cells.cell.map(weights)/cells.groupby("cell").cell.transform("size")
            w=cells.groupby("height_bin").w.sum();w=w/w.sum()
            H=pd.concat([H,pd.DataFrame(dict(height=w.index,w=w.values,cam=cam,h=h,kind="full_cell"))])
    for g in Q.itertuples():
        i=int(g.cell);x=G.iloc[i]
        assert method[i]==1 and abs(x.z-g.z_coarse)<1e-4 and abs(x.la-g.coarse_lat)<1e-7
        for cam in p.PROTECTED:
            loc=F[F.cam==cam].iloc[0];assert p.km(x.la,x.lo,loc.lat,loc.lon)>5
        # Full native 90 m within-cell histogram; retain observed point height
        # separately. Camera band histograms use the original native support.
        h=native[native.cell==i].height.to_numpy();assert len(h)>=3
        q,w=np.unique(25*np.round(h/25),return_counts=True)
        cam=int(F[F.site==g.site].cam.iloc[0])
        H=pd.concat([H,pd.DataFrame(dict(height=q,w=w/w.sum(),cam=cam,h=g.z_native,kind="full_cell"))])
    F.to_csv(OUT/"reference.csv",index=False);Q.to_csv(OUT/"points.csv",index=False)
    H.to_csv(OUT/"histograms.csv.gz",index=False)
    S,A=schedule();S.to_csv(OUT/"point_schedule.csv",index=False);A.to_csv(OUT/"akagi_observations.csv",index=False)
    C=pd.DataFrame([dict(t=ts.isoformat(),hour=hr,month=mon) for ts,hr,mon in r.slots()])
    C.to_csv(OUT/"camera_schedule.csv",index=False)
    labels=pd.read_csv("data/realfog32_oyama_2019_digitized.csv")
    labels=labels[labels.hour.isin(HOURS)][["quarter","hour","observed"]]
    assert len(labels)==32
    labels.to_csv(OUT/"oyama_labels.csv",index=False)
    print("RF33 prep",S.groupby("site").size().to_dict(),"camera weather slots",len(C),"protected",int((method!=1).sum()),flush=True)
def solar_night(ts,lat,lon):
    # Standard declination/equation of time approximation; no local timezone assumptions.
    t=pd.Timestamp(ts);h=t.hour+t.minute/60
    gamma=2*np.pi/365*(t.dayofyear-1+(h-12)/24)
    decl=.006918-.399912*np.cos(gamma)+.070257*np.sin(gamma)-.006758*np.cos(2*gamma)+.000907*np.sin(2*gamma)-.002697*np.cos(3*gamma)+.00148*np.sin(3*gamma)
    e=229.18*(.000075+.001868*np.cos(gamma)-.032077*np.sin(gamma)-.014615*np.cos(2*gamma)-.040849*np.sin(2*gamma))
    ha=np.deg2rad((h*60+4*lon+e)/4-180)
    angle=np.sin(np.deg2rad(lat))*np.sin(decl)+np.cos(np.deg2rad(lat))*np.cos(decl)*np.cos(ha)
    return float(angle<0)
def season_features(rec,ts,night):
    j=pd.Timestamp(ts)+pd.Timedelta(hours=9)
    ang=2*np.pi*(j.dayofyear-1)/365.25
    cold=float(j.month in [11,12,1,2,3,4])
    rec.update(season_sin=np.sin(ang),season_cos=np.cos(ang),night=night,
        persist_cold=rec["persistence_h"]*cold,persist_night=rec["persistence_h"]*night,
        cooling_cold=rec["night_lw_loss"]*cold,
        inv_cold=rec["inv_strength"]*cold,inv_night=rec["inv_strength"]*night,
        transport_cold=rec["ivt700"]*cold,transport_contact=rec["ivt700"]*rec["contact"])
    return rec
def layers(v):
    return a.cloud_layers(v["z"][::-1],v["cc"][::-1],v["lw"][::-1],float(v["sp"]))
def profile(v,height):
    z=v["z"]/9.80665;t=v["t"];q=v["q"];u=v["u"];w=v["v"]
    pp=np.array(core.LV,float);sp=float(v["sp"])/100
    ok=(pp<=sp)&np.isfinite(z+t+q+u+w)
    z,t,q,u,w,pp=[k[ok][::-1] for k in (z,t,q,u,w,pp)]
    if len(z)<4 or np.any(np.diff(z)<=0):raise ValueError("nonmonotonic profile")
    d=np.diff(t)/np.diff(z)*1000;mid=(z[:-1]+z[1:])/2
    near=(mid>=height-500)&(mid<=height+1000)
    inv=float(max(0,np.max(d[near]))) if near.any() else 0.
    invon=float(np.any((d>0)&near))
    # Pressure-integrated moisture transport from surface down to 700 hPa.
    upper=min(1000,sp);ps=np.r_[upper,pp[(pp<upper)&(pp>700)],700]
    if upper>700 and pp.min()<=700:
        vx=np.interp(ps,pp[::-1],(q*u)[::-1]);vy=np.interp(ps,pp[::-1],(q*w)[::-1])
        ivt=float(np.hypot(np.trapezoid(vx,ps*100),np.trapezoid(vy,ps*100))/9.80665)
    else:ivt=0.
    qwind=float(1000*np.interp(height,z,q)*np.hypot(np.interp(height,z,u),np.interp(height,z,w)))
    return inv,invon,ivt,qwind
def physics(v,prev,nh,nw,ch,cw,height,ts,lat,lon,full=None):
    L=layers(v)
    f=a.layer_stats(nh,L);c=a.layer_stats(ch,L)
    ct=float(nw@f[:,0]);ctc=float(cw@c[:,0])
    # Consecutive sampled contact of each terrain-height bin, not a true hourly spell length.
    alive=f[:,0].copy();dur=np.zeros_like(alive)
    for old in prev:
        alive*=a.layer_stats(nh,layers(old))[:,0];dur+=3*alive
    inv,invon,ivt,qwind=profile(v,height)
    night=solar_night(ts,lat,lon)
    loss=max(0,-float(v["lw_net"]))*night
    moist=np.clip(1-(float(v["t2m"])-float(v["d2m"]))/10,0,1)
    rec=dict(contact=ct,base_gap=float(nw@f[:,1]),top_gap=float(nw@f[:,2]),
        contact_delta=ct-ctc,persistence_h=float(nw@dur),
        night_lw_loss=loss,night_moist_cooling=loss*moist,inv_strength=inv,inv_occurrence=invon,
        ivt700=ivt,qwind_native=qwind)
    if full is not None:
        h,w=full;al=a.layer_stats(h,L)[:,0];rec["full_cell_contact"]=float(w@al)
        du=np.zeros_like(al)
        for old in prev:
            al*=a.layer_stats(h,layers(old))[:,0];du+=3*al
        rec["full_cell_persistence_h"]=float(w@du)
    else:
        rec["full_cell_contact"]=ct;rec["full_cell_persistence_h"]=float(nw@dur)
    return season_features(rec,ts,night)
def open_era():
    import xarray as xr
    ds=xr.open_zarr(r.ERA,chunks=None,storage_options={"token":"anon"})
    assert set(VARS.values())<=set(ds.data_vars), sorted(set(VARS.values())-set(ds.data_vars))
    units=str(ds[VARS["lw_net"]].attrs.get("units",""))
    print("ERA LW units",units,flush=True)
    assert units and ("J" in units or "W" in units),units
    return ds,3600. if "J" in units else 1.
def probe():
    ds,fac=open_era()
    q=ds[VARS["lw_net"]].sel(time=np.datetime64("2019-01-01T15:00")).isel(latitude=218,longitude=557).values
    print("ERA variable probe",float(q),fac,flush=True)
    assert np.isfinite(q)
def weather(mode,part,n):
    # Point weather: actual date grids; camera weather: fixed RF31 climatological sampling.
    ds,fac=open_era()
    F=pd.read_csv("prep/reference.csv");Q=pd.read_csv("prep/points.csv").set_index("site")
    H=pd.read_csv("prep/histograms.csv.gz")
    hist={(int(cam),h,k):(x.height.to_numpy(),x.w.to_numpy()) for (cam,h,k),x in H.groupby(["cam","h","kind"])}
    for _,(h,w) in hist.items():assert np.isclose(w.sum(),1)
    if mode=="point":
        S=pd.read_csv("prep/point_schedule.csv")
        loc=Q.reset_index();M=b.setup_model()
        # Both actual-site and coarse release pixel coordinates within bilinear box.
        xs=np.r_[loc.lon,loc.coarse_lon];ys=np.r_[loc.lat,loc.coarse_lat]
    else:
        S=pd.read_csv("prep/camera_schedule.csv");loc=F[F.kind=="camera"].drop_duplicates("cam")
        xs=loc.lon;ys=loc.lat;M=None
    lat,lon=ds.latitude.values,ds.longitude.values
    bi=np.flatnonzero((lat>=np.floor(min(ys)*4)/4)&(lat<=np.ceil(max(ys)*4)/4))
    bj=np.flatnonzero((lon>=np.floor(min(xs)*4)/4)&(lon<=np.ceil(max(xs)*4)/4))
    bi,bj=slice(bi[0],bi[-1]+1),slice(bj[0],bj[-1]+1)
    la,lo=lat[bi],lon[bj];lv=[list(ds.level.values).index(v) for v in core.LV]
    primary=set(VARS) if mode=="point" else {"z","cc","lw","sp","t","q","u","v","lw_net","t2m","d2m"}
    def read(ts,k):
        for attempt in range(4):
            try:
                x=ds[VARS[k]].sel(time=np.datetime64(ts)).isel(latitude=bi,longitude=bj)
                if k in PRESS:x=x.isel(level=lv).transpose("level","latitude","longitude")
                else:x=x.transpose("latitude","longitude")
                v=np.asarray(x.values,np.float32)
                return k,v/fac if k=="lw_net" else v
            except Exception as e:print("retry",ts,k,attempt,str(e)[:100],flush=True);time.sleep(2**attempt)
        raise RuntimeError(f"missing ERA5 {ts} {k}")
    T=np.array_split(sorted(S.t.unique()),n)[part]
    T=[pd.Timestamp(t) for t in T];main=set(T)
    want=sorted(set(T)|{t-pd.Timedelta(hours=3*k) for t in T for k in range(1,LOOK+1)})
    cache={};out=[]
    with ThreadPoolExecutor(8) as pool:
        for z,ts in enumerate(want):
            V=dict(pool.map(lambda k:read(ts,k),sorted(primary if ts in main else CLOUD)))
            cache[ts]=V
            if ts not in main:continue
            prev=[cache[ts-pd.Timedelta(hours=3*k)] for k in range(1,LOOK+1)]
            def at(d,i,j):return {k:v[...,i,j] for k,v in d.items()}
            if mode=="point":
                for row in S[S.t==ts.isoformat()].itertuples():
                    g=Q.loc[row.site];f=F[F.site==row.site].iloc[0];cam=int(f.cam);h=f.h
                    i,j=np.argmin(abs(la-g.lat)),np.argmin(abs(lo-g.lon))
                    nh,nw=hist[cam,h,"native"];ch,cw=hist[cam,h,"coarse"]
                    rec=physics(at(V,i,j),[at(x,i,j) for x in prev],nh,nw,ch,cw,g.z_native,ts,g.lat,g.lon,hist[cam,h,"full_cell"])
                    VV={**V,"lat":la,"lon":lo}
                    rec.update(site=row.site,t=ts.isoformat(),period_coarse=b.coarse_prob(VV,g,M),native_direct=b.coarse_prob(VV,g,M,True))
                    out.append(rec)
            else:
                hr=int(S[S.t==ts.isoformat()].hour.iloc[0])
                for g in F[(F.kind=="camera")&(F.hr==hr)].itertuples():
                    i,j=np.argmin(abs(la-g.lat)),np.argmin(abs(lo-g.lon))
                    nh,nw=hist[g.cam,g.h,"native"];ch,cw=hist[g.cam,g.h,"coarse"]
                    rec=physics(at(V,i,j),[at(x,i,j) for x in prev],nh,nw,ch,cw,g.z_native,ts,g.lat,g.lon,hist[g.cam,g.h,"full_cell"])
                    rec.update(cam=g.cam,h=g.h,hr=hr,t=ts.isoformat());out.append(rec)
            # Keep only time frames needed for next 9-hour histories.
            cache={k:x for k,x in cache.items() if k>=ts-pd.Timedelta(hours=9)}
            if len(out) and (z%10==0 or z==len(want)-1):print("RF33",mode,part,z+1,"/",len(want),ts,"rows",len(out),flush=True)
    assert out
    Path("wx").mkdir(exist_ok=True);pd.DataFrame(out).to_csv(f"wx/{mode}-{part:02}.csv.gz",index=False)
def weighted(x,cols):
    return {c:float(np.average(x[c],weights=x.weight)) for c in cols}
def fit(tr,te,cols,alpha=1.,cap=.75):
    w=r.weights(tr);X=tr[cols].to_numpy(float);Y=te[cols].to_numpy(float)
    mu=np.average(X,axis=0,weights=w);sd=np.maximum(np.sqrt(np.average((X-mu)**2,axis=0,weights=w)),1e-6)
    m=Ridge(alpha=alpha).fit((X-mu)/sd,r.log(tr.seen.to_numpy())-r.log(tr.raw_baseline.to_numpy()),sample_weight=w)
    return np.clip(m.predict(np.clip((Y-mu)/sd,-3,3)),-cap,cap)
def arms():
    allcol=GEO+PHYS+SEAS+INT
    return {"elevation_refit":GEO,"season_elevation":GEO+SEAS,"physics":GEO+PHYS,
        "season_physics":allcol,**{"without_"+k:[c for c in allcol if c not in BLOCKS[k]+INTER[k]] for k in BLOCKS}}
def mean_groups(D,keys,cols):
    return pd.DataFrame([dict(zip(keys,k),weight=x.weight.sum(),samples=len(x),**weighted(x,cols)) for k,x in D.groupby(keys)])
def score():
    F=pd.read_csv("prep/reference.csv");S=pd.read_csv("prep/point_schedule.csv");A=pd.read_csv("prep/akagi_observations.csv")
    Q=pd.read_csv("prep/points.csv");C=pd.read_csv("prep/camera_schedule.csv");labels=pd.read_csv("prep/oyama_labels.csv")
    wc=pd.concat([pd.read_csv(x) for x in sorted(glob.glob("allwx/**/camera-*.csv.gz",recursive=True))],ignore_index=True)
    wp=pd.concat([pd.read_csv(x) for x in sorted(glob.glob("allwx/**/point-*.csv.gz",recursive=True))],ignore_index=True)
    assert not wp.duplicated(["site","t"]).any() and not wc.duplicated(["cam","h","hr","t"]).any()
    D=S.merge(wp,on=["site","t"],how="left",validate="1:1",indicator=True)
    assert len(D)==len(wp)==len(S) and (D._merge=="both").all()
    assert np.isfinite(D[FEATS+["period_coarse","native_direct"]]).all().all()
    X=wc.merge(C[["t","hour"]],on="t",validate="m:1");assert (X.hr==X.hour).all()
    FF=F[F.kind=="camera"].drop(columns=[k for k in FEATS if k in F]).copy()
    counts=X.groupby(["cam","h","hr"]).size();expected=C.groupby("hour").size()
    assert set(counts.index)==set(map(tuple,FF[["cam","h","hr"]].to_numpy()))
    assert all(n==expected.loc[hr] for (cam,h,hr),n in counts.items())
    CF=FF.merge(X.groupby(["cam","h","hr"],as_index=False)[FEATS].mean(),on=["cam","h","hr"],validate="1:1")
    assert np.isfinite(CF[FEATS]).all().all()
    pg=mean_groups(D,["site","quarter","hour"],FEATS+["period_coarse","native_direct","full_cell_contact"]).merge(Q,on="site",validate="m:1")
    pg["baseline"]=pg.period_coarse;pg["raw_baseline"]=pg.period_coarse
    pg["region"]=pg.site;pg["cam"]=np.where(pg.site=="Tanzawa_Oyama",900001,900002)
    pg=pg.merge(labels.rename(columns={"observed":"seen"}).assign(site="Tanzawa_Oyama"),on=["site","quarter","hour"],how="left",validate="1:1")
    oy=pg[pg.site=="Tanzawa_Oyama"].copy();ak=pg[pg.site=="Akagi"].copy()
    H=CF[CF.cam.isin(r.TEST)].copy();assert H.eligible.all()
    tr=r.exclusion(CF[~CF.cam.isin(r.TEST)],pd.concat([H,oy,ak],ignore_index=True))
    assert tr.region.nunique()>=4 and not set(tr.region)&set(pd.concat([H,oy,ak]).region)
    print("TRAIN",sorted(tr.region.unique()),"external",sorted(H.site.unique()),flush=True)
    columns=arms();preds=[];coefs=[]
    # Camera-only independently tests Oyama, Akagi, three fixed camera mountains.
    # Development variant adds only Oyama 2019 aggregates; does not score Oyama as held-out.
    for protocol,train,tests in [("camera_only",tr,[("camera",H),("oyama",oy),("akagi",ak)]),
                                 ("oyama_development",pd.concat([tr,oy],ignore_index=True),[("camera",H),("akagi",ak)])]:
        for typ,te in tests:
            te=te.copy();te["protocol"]=protocol;te["panel"]=typ
            te["frozen_subgrid"]=expit(r.log(te.baseline.to_numpy())+fit(tr,te,GEO,alpha=4,cap=.5))
            for name,cols in columns.items():
                for alpha,suffix in [(1.,""),(4.,"_alpha4")]:
                    sh=fit(train,te,cols,alpha=alpha)
                    te["shift_"+name+suffix]=sh
                    te[name+suffix]=expit(r.log(te.baseline.to_numpy())+sh)
            te["period_baseline"]=te.baseline
            preds.append(te)
    P=pd.concat(preds,ignore_index=True);P.to_csv(OUT/"group_predictions.csv.gz",index=False)
    D.to_csv(OUT/"point_timeseries.csv.gz",index=False);CF.to_csv(OUT/"camera_features.csv",index=False)
    models=["period_baseline","frozen_subgrid"]+[k+s for k in columns for s in ["","_alpha4"]]
    scores=[]
    def result(prot,site,panel,obs,pred,model,n):
        scores.append(dict(protocol=prot,site=site,panel=panel,arm=model,n=n,observed=obs,predicted=pred,
            error_pp=100*(pred-obs),abs_error_pp=100*abs(pred-obs)))
    for (protocol,panel),P0 in P.groupby(["protocol","panel"]):
        if panel=="camera":
            for site,q in P0.groupby("site"):
                for model in models:
                    scores.append(dict(protocol=protocol,site=site,panel="warm_day_band",arm=model,n=len(q),
                    observed=q.seen.mean(),predicted=q[model].mean(),error_pp=100*(q[model]-q.seen).mean(),abs_error_pp=100*abs(q[model]-q.seen).mean()))
        elif panel=="oyama":
            for model in models:
                result(protocol,"Tanzawa_Oyama","2019_annual",.35,float(np.average(P0[model],weights=P0.weight)),model,len(P0))
                for nm,g in [("quarter_hour_all",P0),*[(f"quarter_{k}",x) for k,x in P0.groupby("quarter")],("night",P0[P0.hour.isin([0,3,21])]),("day",P0[P0.hour.isin([9,12,15])])]:
                    scores.append(dict(protocol=protocol,site="Tanzawa_Oyama",panel=nm,arm=model,n=len(g),
                    observed=g.seen.mean(),predicted=g[model].mean(),error_pp=100*(g[model]-g.seen).mean(),abs_error_pp=100*abs(g[model]-g.seen).mean()))
        else:
            # Apply same pooled quarter-hour shifts to per-year baseline groups.
            ag=mean_groups(D[D.site=="Akagi"],["year","quarter","hour"],["period_coarse","native_direct"])
            shifts=P0[["quarter","hour","baseline","frozen_subgrid",*["shift_"+m for m in models if m not in ["period_baseline","frozen_subgrid"]]]].copy()
            shifts["shift_frozen_subgrid"]=r.log(shifts.frozen_subgrid)-r.log(shifts.baseline)
            ag=ag.merge(shifts.drop(columns=["baseline","frozen_subgrid"]),on=["quarter","hour"],validate="m:1")
            ag["period_baseline"]=ag.period_coarse
            for model in models[1:]:ag[model]=expit(r.log(ag.period_coarse.to_numpy())+ag["shift_"+model])
            ag.to_csv(OUT/f"akagi_{protocol}_year_quarter_hour.csv",index=False)
            for model in models:
                obs=A.fog_hours.sum()/A.total_hours.sum()
                result(protocol,"Akagi","2009-2016_pooled",obs,float(np.average(ag[model],weights=ag.weight)),model,len(ag))
                for x in A.itertuples():
                    g=ag[ag.year==x.year];result(protocol,"Akagi",str(x.year),x.fog_hours/x.total_hours,float(np.average(g[model],weights=g.weight)),model,len(g))
    Z=pd.DataFrame(scores);Z.to_csv(OUT/"scores.csv",index=False)
    primary=Z[Z.panel.isin(["warm_day_band","2019_annual","quarter_hour_all","2009-2016_pooled"])]
    primary.to_csv(OUT/"primary_scores.csv",index=False)
    print(primary.pivot(index=["protocol","site","panel"],columns="arm",values="abs_error_pp")[["period_baseline","frozen_subgrid","elevation_refit","season_elevation","physics","season_physics"]].round(2).to_string(),flush=True)
    GATE=dict(release_modified=False,all_oyama_day_bins=int((D.site=="Tanzawa_Oyama").sum()),point_rows=len(D),camera_rows=len(X),
        training_regions=sorted(tr.region.unique()),target_site_exclusions=sorted(set(H.site)|{"Akagi","Tanzawa_Oyama"}),
        oyama_development_not_independent=True,measurement="camera warm daytime band fractions; Akagi survey-window fog sensor; Oyama digitized quarterly visibility")
    (OUT/"decision.json").write_text(json.dumps(GATE,indent=2))
def selftest():
    S,A=schedule();assert set(S.hour)==set(HOURS)
    assert solar_night("2019-06-01T15:00",35,139)==1 and solar_night("2019-06-01T03:00",35,139)==0
    v=dict(z=np.arange(14)[::-1]*500.*9.80665,cc=np.ones(14)*.5,lw=np.ones(14)*2e-5,sp=101000,
        t=np.linspace(250,295,14),q=np.linspace(.001,.01,14),u=np.ones(14)*5,v=np.ones(14)*3,lw_net=-40,t2m=290,d2m=288)
    rec=physics(v,[v,v,v],np.array([1000.,1250.]),np.array([.5,.5]),np.array([1000]),np.array([1.]),1250.,"2019-06-01T15:00",35,139)
    assert rec["persistence_h"]==9 and rec["night_lw_loss"]==40 and rec["ivt700"]>0
    print("RF33 selftest",S.groupby("site").size().to_dict(),rec)
if __name__=="__main__":
    mode=sys.argv[1]
    if mode in ["point","camera"]:weather(mode,int(sys.argv[2]),int(sys.argv[3]))
    else:globals()[mode]()
