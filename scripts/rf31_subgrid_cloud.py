"""RF31 frozen v1.2: native DEM support and cloud-position varying correction.
All calculations are research-only. Read-only release archives.
"""
import json, sys, glob, time, io
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import pandas as pd
from scipy.special import expit
import rf28_physical_transfer as r
import rf30_protected_gate as p

O=Path("rf31"); O.mkdir(exist_ok=True)
K=r.KEY
HOURS=[9,12,15]
CAM=r.CAMS
# Published independent benchmarks (not training, and not interchangeable).
OYAMA=dict(site="Tanzawa_Oyama",cam=900001,lat=35+26/60+27/3600,lon=139+13/60+52/3600,
 elevation=1252.,kind="annual_visibility",seen=.30,alt_seen=.35,
 source="https://waseda.repo.nii.ac.jp/record/2002460/files/Honbun-9522.pdf",
 reference="Sec 2.3.1 p.52, 2009-2019 mean / 2019 sensitivity; summit coordinates GSI")
AKAGI=dict(site="Akagi",cam=900002,lat=36.5378,lon=139.1814,elevation=1500.,
 kind="seasonal_sensor",source="https://www.pref.gunma.jp/uploaded/attachment/44894.pdf",
 reference="Umeda et al. 2017 Table 1, 2009-2016; station coordinates Ministry of Environment report https://www.biodic.go.jp/moni1000/findings/reports/pdf/h20_inland_waters.pdf")
AKAGI_YEARS=[
 (2009,"05-12","12-14",4674,8,763,19),(2010,"05-10","12-06",4689,57,548,20),
 (2011,"05-09","12-05",5026,20,789,33),(2012,"05-01","12-10",5349,44,767,17),
 (2013,"04-30","12-09",4883,24,684,24),(2014,"05-26","12-01",3948,57,583,33),
 (2015,"05-11","12-07",5025,12,595,34),(2016,"04-25","12-05",4411,48,719,49)]
def akagi_data():
    a=pd.DataFrame(AKAGI_YEARS,columns=["year","start","end","total_h","total_min","fog_h","fog_min"])
    a["total_hours"]=a.total_h+a.total_min/60;a["fog_hours"]=a.fog_h+a.fog_min/60
    a["fraction"]=a.fog_hours/a.total_hours
    a.to_csv(O/"akagi_observed_table1.csv",index=False)
    # Exposure weights use scheduled calendar dates; times lost to interruptions
    # are unknown, so this seasonal comparison is an approximation.
    d=np.zeros(12)
    for x in a.itertuples():
        t=pd.date_range(f"{x.year}-{x.start}",f"{x.year}-{x.end}",freq="D")
        d+=np.bincount(t.month,minlength=13)[1:]*(x.total_hours/len(t))
    return a.fog_hours.sum()/a.total_hours.sum(),d/d.sum()
def native_dem(G,indices,xy,rr,cc):
    """Actual DEM sample centres inside each release grid cell; no resampling."""
    import requests, rasterio as rio
    import stewartia_species as ss
    from rasterio.windows import Window
    Path("demcache").mkdir(exist_ok=True)
    ids=np.asarray(sorted(set(map(int,indices))))
    # Tiles that intersect the release cells, incl. whole-degree borders.
    tiles=set()
    for i in ids:
        g=G.iloc[i]
        for a in (int(np.floor(g.la-.0026)),int(np.floor(g.la+.0026))):
            for b in (int(np.floor(g.lo-.0026)),int(np.floor(g.lo+.0026))):tiles.add((a,b))
    wanted={int(rr[i])*100000+int(cc[i]):int(i) for i in ids}
    def fetch(tile):
        a,b=tile; f=Path("demcache")/f"{a}_{b}.tif";url=ss.glo90(b,a)
        for j in range(3):
            try:
                resp=requests.get(url,timeout=90);resp.raise_for_status();f.write_bytes(resp.content)
                with rio.open(f) as ds:
                    assert str(ds.crs)=="EPSG:4326"; z=ds.read(1,masked=True).filled(np.nan).astype(float) if ds.dtypes[0].startswith("float") else ds.read(1).astype(float)
                    if ds.nodata is not None:z[z==ds.nodata]=np.nan
                    ir,ic=np.indices(z.shape);x=ds.transform.c+(ic+.5)*ds.transform.a;y=ds.transform.f+(ir+.5)*ds.transform.e
                    col=np.floor((x-xy.c)/xy.a).astype(int);row=np.floor((y-xy.f)/xy.e).astype(int)
                    key=row.astype(np.int64)*100000+col
                    ok=np.isin(key,np.array(list(wanted),np.int64))&np.isfinite(z)&(z>=0)&(z<5000)
                    return pd.DataFrame(dict(cell=[wanted[int(k)] for k in key[ok]],lat=y[ok],lon=x[ok],height=z[ok]))
            except Exception as e:
                print("DEM retry",tile,j,str(e)[:120],flush=True);time.sleep(j+1)
        raise RuntimeError(f"missing DEM tile {tile}")
    with ThreadPoolExecutor(4) as ex:N=pd.concat(list(ex.map(fetch,sorted(tiles))),ignore_index=True)
    assert not N.duplicated(["lat","lon"]).any()
    print("Native DEM",len(tiles),"tiles",len(N),"native samples",N.cell.nunique(),"release cells",flush=True)
    return N
def normalize(x):
    x=np.asarray(x,float)
    if not len(x) or x.sum()<=0:raise ValueError("empty support")
    return x/x.sum()
def hist_row(A,W,kind,cam,h):
    # 25 m bins preserve native spread (<=12.5 m quantization for cloud profiles).
    H=pd.DataFrame({"height":25*np.round(A/25),"w":W}).groupby("height",as_index=False).w.sum()
    H["cam"]=cam;H["h"]=h;H["kind"]=kind
    return H
def prepare():
    import rasterio as rio
    import cloudline as cl
    F=pd.read_csv(r.one("old/**/features.csv"))
    assert len(F)==462 and set(F.cam)==set(CAM)
    G,A,B,M=p.mapdata()
    with rio.open(r.one("v12/**/*_fog_by_hour_may-oct.tif")) as f:
        xy=f.transform;rr,cc=map(np.asarray,rio.transform.rowcol(xy,G.lo,G.la))
    protect=M!=1
    for cam in p.PROTECTED:
        x=F[F.cam==cam].iloc[0];protect|=p.km(G.la,G.lo,x.lat,x.lon)<=5
    assert protect.sum()==2669
    pd.DataFrame(dict(method=M,protected=protect)).value_counts().rename("cells").reset_index().to_csv(O/"protected_counts.csv",index=False)
    gp={}
    for cam,g in F.groupby("cam"):
        q=g.iloc[0]
        d=np.hypot((G.la-q.lat)*111200,(G.lo-q.lon)*111320*np.cos(np.radians(q.lat)))
        gp[cam]=np.flatnonzero(d<=cl.VIEW[cam][2])
    prior=pd.read_csv(r.one("prior/**/prior_stations.csv"))
    inventory=pd.read_csv(r.one("prior/**/station_inventory.csv"),dtype={"s":str})
    novel=inventory[inventory.reason.eq("no_matched_cell")].copy()
    targets=[dict(OYAMA),dict(AKAGI)]
    for i,z in enumerate(novel.itertuples()):
        targets.append(dict(site=z.name,cam=910000+i,lat=z.lat,lon=z.lon,elevation=z.e,kind="visibility",s=z.s,begin=str(z.begin),end=str(z.end),source="NOAA ISD public archive"))
    for a in targets:
        radius=.25 if a["kind"]!="visibility" else .75
        gp[a["cam"]]=np.flatnonzero(p.km(G.la,G.lo,a["lat"],a["lon"])<=radius+.45)
    N=native_dem(G,np.concatenate(list(gp.values())),xy,rr,cc)
    # attach grid-level values to each native sample, not a copied product at 90m.
    N["coarse_z"]=G.z.to_numpy()[N.cell];N["protected"]=protect[N.cell]
    N.to_csv(O/"native_dem_samples.csv.gz",index=False)
    count=N.groupby("cell").height.agg(["count","mean","std","min","max"]).reset_index()
    count["release_z"]=G.z.to_numpy()[count.cell]
    count.to_csv(O/"native_grid_summary.csv",index=False)
    out=[];hists=[];audit=[]
    def emit(cam,h,g,s,w,eligible,kind="camera",extra=None):
        cells=s.cell.to_numpy();w=normalize(w)
        # Native support weights at the observation's elevation band;
        # same coarse-grid probabilities in all arms.
        z_native=float(w@s.height);z_coarse=float(w@s.coarse_z)
        spread=float(np.sqrt(w@((s.height-z_native)**2)))
        # full within-cell spread around the same coarse grid heights
        cstd=count.set_index("cell")["std"].reindex(cells).fillna(0).to_numpy()
        grid_sd=float(w@cstd)
        hists.extend([hist_row(s.height,w,"native",cam,h),hist_row(s.coarse_z,w,"coarse",cam,h)])
        for x in g.itertuples(index=False):
            j=int(x.hr)//3-3;v=float(w@B[j,cells]);raw=float(w@A[j,cells])
            d=dict(cam=cam,h=h,hr=int(x.hr),site=x.site,region=x.region,lat=float(x.lat),lon=float(x.lon),kind=kind,
                    z_native=z_native,z_coarse=z_coarse,dz=z_native-z_coarse,subgrid_sd=grid_sd,band_sd=spread,
                    baseline=v,raw_baseline=raw,original_baseline=float(getattr(x,"baseline",v)),
                    eligible=eligible,seen=float(getattr(x,"seen",np.nan)),n=float(getattr(x,"n",np.nan)),
                    support_native=len(s),support_cells=len(set(cells)),protected_weight=float(w@protect[cells]))
            if extra:d.update(extra)
            out.append(d)
    # Equal area native pixel centres; common 50 m Gaussian elevation-band weights,
    # truncated at +/-100 m; do not extrapolate unsupported camera bands.
    for cam,g in F.groupby("cam"):
        t=N[N.cell.isin(gp[cam])].copy()
        strict_eligible=not protect[gp[cam]].any()
        for h,g1 in g.groupby("h"):
            s=t[abs(t.height-h)<=100].copy()
            if len(s)<3:
                audit.append(dict(cam=cam,h=h,kind="camera",status="insufficient_native_band_support",n=len(s)));continue
            w=np.exp(-.5*((s.height-h)/50)**2)
            emit(cam,h,g1,s,w,strict_eligible)
    # Direct published bench and previously unmatched stations, kept out of training.
    obs_akagi,akagi_w=akagi_data()
    with rio.open(r.one("v12/**/*_fog.tif")) as f:
        annual=f.read(3)[rr,cc]*1e-4
    with rio.open(r.one("v12/**/*_fog_by_month.tif")) as f:
        monthly=f.read()[:,rr,cc]*1e-4
    old=F[["lat","lon","site"]].drop_duplicates()
    for a in targets:
        cam=a["cam"];s=N[N.cell.isin(gp[cam])].copy()
        s["distance"]=p.km(s.lat,s.lon,a["lat"],a["lon"])
        s["height_error"]=abs(s.height-a["elevation"])
        radius=.25 if a["kind"]!="visibility" else .75
        s=s[(s.distance<=radius)&(s.height_error<=100)&~s.protected].copy()
        row={**a,"matched_native_count":len(s),"radius_km":radius,
             "nearest_prior_camera_km":float(p.km(old.lat,old.lon,a["lat"],a["lon"]).min()),
             "nearest_prior_mountain_km":float(p.km(prior[prior.e>=600].lat,prior[prior.e>=600].lon,a["lat"],a["lon"]).min())}
        audit.append(row)
        if not len(s):row["status"]="no_native_match";continue
        # Select nearest actual native DEM sample within tolerance; compare exact
        # containing released grid cell. Point profile evaluated at observed height.
        s=s.sort_values(["distance","height_error","cell"]).iloc[:1].copy();i=int(s.cell.iloc[0])
        row.update(status="native_matched",native_z=float(s.height.iloc[0]),coarse_z=float(G.z.iloc[i]),
                   native_distance_km=float(s.distance.iloc[0]),cell=i,
                   coarse_lat=float(G.la.iloc[i]),coarse_lon=float(G.lo.iloc[i]))
        s["height"]=a["elevation"]
        g=pd.DataFrame([dict(hr=h,site=a["site"],region=a["site"],lat=a["lat"],lon=a["lon"]) for h in HOURS])
        if a["kind"]=="visibility":
            import realfog as rf
            years=range(max(1991,int(a["begin"][:4])),min(2020,int(a["end"][:4]))+1)
            with ThreadPoolExecutor(5) as ex:D=[d for d in ex.map(rf.isd,[(y,a["s"]) for y in years]) if d is not None and len(d)]
            if not D:row["status"]="no_isd_reports";continue
            d=pd.concat(D,ignore_index=True)
            for c in ["LATITUDE","LONGITUDE","ELEVATION"]:d[c]=pd.to_numeric(d[c],errors="coerce")
            ok=(p.km(d.LATITUDE,d.LONGITUDE,a["lat"],a["lon"])<=1)&(abs(d.ELEVATION-a["elevation"])<=100)
            d=d[d.vis.notna()&ok].copy()
            if not len(d):row["status"]="no_valid_visibility";continue
            d["jst"]=d.t+pd.Timedelta(hours=9);d["hr"]=d.jst.dt.hour;d["mon"]=d.jst.dt.month;d["year"]=d.jst.dt.year
            d=d[d.hr.isin(HOURS)&d.mon.between(5,10)].copy()
            ww=pd.to_numeric(d.ww,errors="coerce");aw=pd.to_numeric(d.aw,errors="coerce")
            snow=ww.isin([36,37,38,39])|ww.between(70,79)|ww.between(83,88)|aw.between(70,78)|aw.between(85,87)
            d=d[~snow];d=d[d.groupby("t").vis.transform("nunique")==1].drop_duplicates("t");d["seen"]=(d.vis<1000).astype(float)
            d.to_csv(O/f"{a['s']}_native_screened.csv.gz",index=False)
            C=d.groupby(["mon","hr"]).agg(n=("seen","size"),years=("year","nunique"),seen=("seen","mean"))
            row["valid_reports"]=len(d)
            if len(C)!=18 or C.n.min()<50 or C.years.min()<3:row["status"]="insufficient_balanced_visibility";continue
            g["seen"]=[C.xs(h,level="hr").seen.mean() for h in HOURS]
            g["n"]=[C.xs(h,level="hr").n.sum() for h in HOURS]
            extra=dict(benchmark_obs=np.nan,benchmark_baseline=np.nan,benchmark_weight=np.nan)
            row["status"]="visibility_accepted"
        elif a["kind"]=="annual_visibility":
            extra=dict(benchmark_obs=a["seen"],benchmark_alt=a["alt_seen"],benchmark_baseline=annual[i],benchmark_weight=1/16)
        else:
            extra=dict(benchmark_obs=obs_akagi,benchmark_alt=np.nan,benchmark_baseline=float(akagi_w@monthly[:,i]),benchmark_weight=float(akagi_w[4:10].sum()/8))
        emit(cam,a["elevation"],g,s,[1.],True,a["kind"],extra)
    D=pd.DataFrame(out);D.to_csv(O/"model_geometry.csv",index=False)
    pd.concat(hists,ignore_index=True).to_csv(O/"height_histograms.csv.gz",index=False)
    pd.DataFrame(audit).to_csv(O/"observation_support_audit.csv",index=False)
    print("Geometry support",D.groupby(["kind","site","eligible"]).size().to_string(),flush=True)
    print("Additional support",pd.DataFrame(audit).query("kind != 'camera'").to_string(index=False),flush=True)
    assert D[D.kind=="camera"].region.nunique()>=8
def cloud_layers(z,cc,lw,sp):
    ok=(r.LEVELS<=sp/100)&np.isfinite(z+cc+lw)
    z=z[ok]/9.80665;cc=cc[ok];lw=lw[ok]
    if len(z)<4 or np.any(np.diff(z)<=0):raise ValueError("profile")
    edges=np.r_[z[0]-(z[1]-z[0])/2,(z[:-1]+z[1:])/2,z[-1]+(z[-1]-z[-2])/2]
    ids=np.flatnonzero(np.diff(np.r_[False,(cc>=.2)&(lw>=1e-5),False].astype(int)))
    return np.asarray([(edges[a],edges[b]) for a,b in zip(ids[::2],ids[1::2])],float).reshape(-1,2)
def layer_stats(height,layer):
    H=np.asarray(height,float)
    if not len(layer):return np.stack([np.zeros_like(H),np.full_like(H,3),np.full_like(H,3),np.zeros_like(H),np.zeros_like(H),np.ones_like(H)],axis=1)
    a,b=layer.T
    dist=np.maximum(np.maximum(a[None,:]-H[:,None],H[:,None]-b[None,:]),0)
    i=dist.argmin(axis=1);lo=a[i];hi=b[i]
    return np.stack([(H>=lo)&(H<=hi),np.clip((lo-H)/1000,0,3),np.clip((H-hi)/1000,0,3),H<lo,H>hi,np.zeros_like(H)],axis=1).astype(float)
CLOUD=["contact","base_gap","top_gap","below_layer","above_layer","no_layer"]
def weather(part,n):
    import xarray as xr
    D=pd.read_csv(r.one("prep/**/model_geometry.csv"));H=pd.read_csv(r.one("prep/**/height_histograms.csv.gz"))
    ds=xr.open_zarr(r.ERA,chunks=None,storage_options={"token":"anon"})
    C=D.groupby("cam")[["lat","lon"]].first();lat=ds.latitude.values;lon=ds.longitude.values
    ix=np.array([np.argmin(abs(lat-x)) for x in C.lat]);jx=np.array([np.argmin(abs(lon-x)) for x in C.lon])
    bi=slice(ix.min(),ix.max()+1);bj=slice(jx.min(),jx.max()+1)
    lv=[list(ds.level.values).index(v) for v in r.LEVELS];pos={c:(i-ix.min(),j-jx.min()) for c,i,j in zip(C.index,ix,jx)}
    variables={k:r.VARS[k] for k in ["z","cc","lw","sp"]}
    grouped={}
    for k,g in H.groupby(["cam","h","kind"]):
        grouped[k]=(g.height.to_numpy(),g.w.to_numpy())
        assert np.isclose(g.w.sum(),1)
    def read(arg):
        ts,key=arg
        for attempt in range(4):
            try:
                a=ds[variables[key]].sel(time=np.datetime64(ts)).isel(latitude=bi,longitude=bj)
                if key!="sp":a=a.isel(level=lv).transpose("level","latitude","longitude")
                else:a=a.transpose("latitude","longitude")
                return key,np.asarray(a.values,dtype=np.float32)
            except Exception as e: print("ERA retry",ts,key,attempt,str(e)[:120],flush=True);time.sleep(2**attempt)
        return key,None
    T=r.slots()[part::n];out=[]
    with ThreadPoolExecutor(4) as pool:
        for ts,hr,mon in T:
            V=dict(pool.map(read,[(ts,k) for k in variables]))
            if any(v is None for v in V.values()):continue
            for cam,g in D[D.hr==hr].groupby("cam"):
                i,j=pos[cam]
                try: L=cloud_layers(V["z"][:,i,j],V["cc"][:,i,j],V["lw"][:,i,j],float(V["sp"][i,j]))
                except ValueError:continue
                for a in g.itertuples():
                    row=dict(cam=cam,h=a.h,hr=hr,mon=mon,t=str(ts))
                    for kind in ["native","coarse"]:
                        z,w=grouped[(cam,a.h,kind)]
                        v=w@layer_stats(z,L)
                        row.update({kind+"_"+k:f for k,f in zip(CLOUD,v)})
                    out.append(row)
            print("RF31 ERA",part,ts,"rows",len(out),flush=True)
    assert out
    Path("wx").mkdir(exist_ok=True)
    pd.DataFrame(out).to_csv(f"wx/part-{part:02}.csv.gz",index=False)
def arms():
    e=["z_native","dz","subgrid_sd"]
    c=e+["native_contact","native_base_gap","native_top_gap"]
    return {"elevation_coarse":["z_coarse"],"elevation_subgrid":e,
            "cloud_additive":c,"cloud_adaptive":c+["contact_delta","signed_dz","contact_spread"]}
def model(train,test,mode):
    from sklearn.linear_model import Ridge
    assert train.region.nunique()>=4
    assert not set(train.region)&set(test.region)
    W=r.weights(train);y=r.log(train.seen.to_numpy())-r.log(train.raw_baseline.to_numpy())
    P=test.copy();P["panel"]=mode;P["training_regions"]=";".join(sorted(train.region.unique()))
    for name,cols in arms().items():
        X=train[cols].to_numpy(float);Z=test[cols].to_numpy(float)
        mu=np.average(X,axis=0,weights=W);sd=np.maximum(np.sqrt(np.average((X-mu)**2,axis=0,weights=W)),1e-6)
        mod=Ridge(alpha=4).fit((X-mu)/sd,y,sample_weight=W)
        shift=np.clip(mod.predict(np.clip((Z-mu)/sd,-3,3)),-.5,.5)
        P[name]=np.where(P.eligible,expit(r.log(P.baseline.to_numpy())+shift),P.baseline)
        assert np.array_equal(P.loc[~P.eligible,name],P.loc[~P.eligible,"baseline"])
    return P
def score():
    D=pd.read_csv(r.one("prep/**/model_geometry.csv"))
    paths=glob.glob("allwx/**/part-*.csv.gz",recursive=True);assert len(paths)==18
    W=pd.concat([pd.read_csv(f) for f in paths],ignore_index=True)
    assert not W.duplicated(K+["t"]).any()
    C=W.groupby(K+["mon"]).t.nunique().groupby(level=K).agg(["min","size"])
    C.to_csv(O/"weather_coverage.csv")
    assert len(C)==len(D) and (C["min"]>=16).all() and (C["size"]==6).all(),C
    cols=[a+"_"+b for a in ["native","coarse"] for b in CLOUD]
    X=W.groupby(K+["mon"])[cols].mean().groupby(level=K).mean().reset_index()
    D=D.merge(X,on=K,validate="1:1")
    D["contact_delta"]=D.native_contact-D.coarse_contact
    # Below a cloud base, positive dz should increase immersion; above its top,
    # the same displacement can decrease it. Soft mixture of geometric regimes.
    D["signed_dz"]=D.dz*(D.coarse_below_layer-D.coarse_above_layer)
    D["contact_spread"]=D.subgrid_sd*(1-D.coarse_no_layer)
    D.to_csv(O/"features.csv",index=False)
    F=D[D.kind=="camera"];P=[]
    for region in sorted(F.region.unique()):
        te=F[F.region==region];P.append(model(r.exclusion(F,te),te,"old_LOMO"))
    H=F[F.cam.isin(r.TEST)];P.append(model(r.exclusion(F,H),H,"old_fixed_holdout"))
    N=D[D.kind=="visibility"]
    for site,Q in N.groupby("site"):
        tr=r.exclusion(F[~F.cam.isin(r.TEST)],pd.concat([Q,H],ignore_index=True))
        if tr.region.nunique()>=4:P.append(model(tr,Q,"new_visibility"))
    E=D[D.kind.isin(["annual_visibility","seasonal_sensor"])]
    ext=[]
    for site,Q in E.groupby("site"):
        tr=r.exclusion(F[~F.cam.isin(r.TEST)],pd.concat([Q,H],ignore_index=True))
        if tr.region.nunique()<4:continue
        Z=model(tr,Q,"external_aggregate");Z.to_csv(O/f"{site}_hour_predictions.csv",index=False)
        for col in ["baseline",*arms()]:
            # Partial warm-day correction only: product annual/monthly baseline;
            # no extrapolation to winter/night. Sensor proxy is separate.
            a0=Q.benchmark_baseline.iloc[0];weight=Q.benchmark_weight.iloc[0]
            val=a0+(Z[col]-Z.baseline).sum()*weight
            obs=Q.benchmark_obs.iloc[0]
            ext.append(dict(site=site,kind=Q.kind.iloc[0],model=col,observed=obs,prediction=val,mae_pp=100*abs(val-obs),
                            delta_pp=100*(val-a0),alternate_obs=Q.benchmark_alt.iloc[0] if "benchmark_alt" in Q else np.nan,
                            training_regions=Z.training_regions.iloc[0]))
    if ext:pd.DataFrame(ext).to_csv(O/"external_aggregate_scores.csv",index=False)
    Z=pd.concat(P,ignore_index=True);Z.to_csv(O/"predictions.csv",index=False)
    cols=["original_baseline","baseline",*arms()]
    Q=Z[Z.eligible].copy();Q[cols]=100*abs(Q[cols].sub(Q.seen,axis=0))
    S=Q.groupby(["panel","region","site"],as_index=False)[cols].mean();S.to_csv(O/"site_mae_pp.csv",index=False)
    R=S.groupby(["panel","region"],as_index=False)[cols].mean();R.to_csv(O/"region_mae_pp.csv",index=False)
    T=R.groupby("panel")[cols].mean();T.to_csv(O/"panel_mae_pp.csv")
    new=R[R.panel=="new_visibility"];fix=S[(S.panel=="old_fixed_holdout")&(S.site=="Tateyama")]
    decision=dict(new_visibility_regions=int(len(new)),at_least_3=bool(len(new)>=3),
      beats_subgrid_elevation=bool(len(new) and new.cloud_adaptive.mean()<=.9*new.elevation_subgrid.mean()),
      beats_v12_same_support=bool(len(new) and new.cloud_adaptive.mean()<new.baseline.mean()),
      majority=bool(len(new) and (new.cloud_adaptive<new.elevation_subgrid).mean()>.5),
      tateyama_noninferior=bool(len(fix)==1 and (fix.cloud_adaptive<=fix.baseline+.1).all()))
    decision["adopt"]=all(v for k,v in decision.items() if k!="new_visibility_regions")
    decision["release_modified"]=False
    (O/"decision.json").write_text(json.dumps(decision,indent=2))
    print(T.to_string(),flush=True);print(pd.DataFrame(ext).to_string(index=False),flush=True);print(json.dumps(decision),flush=True)
def selftest():
    L=np.array([[1000.,1500.]])
    x=layer_stats([900,1200,1700],L)
    assert np.array_equal(x[:,0],[0,1,0]) and np.array_equal(x[:,3],[1,0,0]) and np.array_equal(x[:,4],[0,0,1])
    assert np.allclose(layer_stats([1000,1500],np.empty((0,2)))[:,5],1)
    print("RF31 synthetic cloud layer tests pass")
if __name__=="__main__":
    arg=sys.argv[1]
    if arg=="prepare":prepare()
    elif arg=="weather":weather(int(sys.argv[2]),int(sys.argv[3]))
    elif arg=="score":score()
    elif arg=="selftest":selftest()
