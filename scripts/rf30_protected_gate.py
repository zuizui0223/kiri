"""RF30: pre-specified, protected v1.2 correction-necessity transfer.
No released raster is written. Novel observations are scored only if provenance,
geometric support, season/time and coverage checks pass.
"""
import io, json, sys
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import pandas as pd
from scipy.special import expit
import rf28_physical_transfer as r

PROTECTED={60,58,59,101,68,100,99,93}
V11="c80c82c0ae5fe5fe61285431c4167044e4e9b666cab6f8d5e649405911075ebe"
PHYS=["ivt","contact","base_gap","top_gap"]
ARMS={"elev":["z"],"ivt":["ivt"],"cloud":["contact","base_gap","top_gap"],
      "physical":PHYS,"elev_physical":["z",*PHYS]}
OUT=Path("rf30"); OUT.mkdir(exist_ok=True)
KEY=r.KEY
HOURS=[9,12,15]
K=[f"k{i}" for i in range(18)]
def km(lat,lon,x,y):
    return np.hypot((np.asarray(lat)-x)*111.2,(np.asarray(lon)-y)*111.2*np.cos(np.deg2rad((np.asarray(lat)+x)/2)))
def mapdata():
    import rasterio as rio
    assert r.sha(r.one("zip/realfog-japan-v1.2.zip"))==r.G12
    assert r.sha(r.one("zip11/realfog-japan-v1.1.zip"))==V11
    G=pd.read_pickle(r.one("land/**/jp.pkl"));G=G[G.z>=600].reset_index(drop=True)
    with rio.open(r.one("v12/**/*_fog_by_hour_may-oct.tif")) as f:
        H=f.read([4,5,6]);xy=f.transform;crs=f.crs;shape=f.shape
        rr,cc=map(np.asarray,rio.transform.rowcol(xy,G.lo,G.la))
        B=H[:,rr,cc]
    with rio.open(r.one("v11/**/*_fog_by_hour_may-oct.tif")) as f:
        assert f.transform==xy and f.crs==crs and f.shape==shape
        A=f.read([4,5,6])[:,rr,cc]
    with rio.open(r.one("v12/**/*_method.tif")) as f:
        assert f.transform==xy and f.crs==crs and f.shape==shape
        M=f.read(1)[rr,cc]
    assert len(G)==344609 and np.isin(M,[1,2,3,4]).all()
    assert (A!=65535).all() and (B!=65535).all() and np.array_equal(A[:,M==1],B[:,M==1])
    assert (M!=1).sum()==1789
    return G,A*1e-4,B*1e-4,M

def prepare():
    import cloudline as c
    import requests
    F=pd.read_csv(r.one("old/**/features.csv"))
    assert len(F)==462 and set(F.cam)==set(r.CAMS)
    G,A,B,M=mapdata()
    protect=M!=1
    for cam in PROTECTED:
        z=F[F.cam==cam].iloc[0]
        protect|=km(G.la,G.lo,z.lat,z.lon)<=5
    # Entire corrected footprint and 5 km camera neighbourhood protected.
    S=[]
    for cam,g in F.groupby("cam"):
        x=g.iloc[0]; R=c.VIEW[cam][2]
        ids=np.flatnonzero(np.hypot((G.la-x.lat)*111200,(G.lo-x.lon)*111320*np.cos(np.radians(x.lat)))<=R)
        for z in g.itertuples(index=False):
            w=np.exp(-.5*((G.z.to_numpy()[ids]-z.h)/50)**2);w/=w.sum()
            v=float(B[z.hr//3-3,ids]@w); raw=float(A[z.hr//3-3,ids]@w)
            assert abs(v-z.baseline)<2e-6,(cam,z.h,z.hr,v,z.baseline)
            S.append(dict(cam=cam,h=z.h,hr=z.hr,raw_baseline=raw,
                          eligible=bool(not protect[ids].any()),protected_weight=float(w@protect[ids])))
    F=F.merge(pd.DataFrame(S),on=KEY,validate="1:1")
    F.to_csv(OUT/"old_features.csv",index=False)
    pd.DataFrame(dict(method=M,protected=protect)).value_counts().rename("cells").reset_index().to_csv(OUT/"mask_counts.csv",index=False)
    # Prior evaluated/fitted station registry. Exclude both identifiers and
    # spatial neighbours, even aliases. Keep only wholly novel mountain regions.
    prior=[]
    for d in ("p6","p5","p2"):
        x=pd.read_pickle(r.one(d+"/**/st.pkl"))
        if "s" not in x:x=x.reset_index()
        prior.append(x[["s","lat","lon","e"]])
    P=pd.concat(prior,ignore_index=True).drop_duplicates("s")
    P.to_csv(OUT/"prior_stations.csv",index=False)
    old=F[["lat","lon","site"]].drop_duplicates()
    resp=requests.get("https://noaa-isd-pds.s3.amazonaws.com/isd-history.csv",timeout=120);resp.raise_for_status()
    I=pd.read_csv(io.StringIO(resp.text),dtype=str);I.columns=I.columns.str.strip()
    I["s"]=I.USAF+I.WBAN
    for k,v in [("lat","LAT"),("lon","LON"),("e","ELEV(M)")]:I[k]=pd.to_numeric(I[v],errors="coerce")
    I=I[(I.CTRY=="JA")&I.e.ge(600)&I.lat.between(24,46)&I.lon.between(122,147)&
        (I.END>="19910501")&(I.BEGIN<="20201031")].drop_duplicates("s",keep="last").copy()
    X=[]; station_obs=[]; geometry=[]
    for n,z in enumerate(I.itertuples(index=False)):
        near=km(G.la,G.lo,z.lat,z.lon); idx=np.flatnonzero((near<=.75)&(abs(G.z-z.e)<=100))
        pk=km(P.lat,P.lon,z.lat,z.lon); ck=km(old.lat,old.lon,z.lat,z.lon)
        mountain=P.e>=600
        pm=float(np.nanmin(pk[mountain])) if mountain.any() else float("inf")
        prev=str(z.s) in set(P.s.astype(str)) or str(z.s)[:5] in set(P.s.astype(str).str[:5])
        # Any prior observation mountain inside 30 km is not novel; stricter
        # RF28 75 km buffer for camera regions (incl. Tateyama).
        reason=("prior_station_id" if prev else "prior_station_3km" if np.nanmin(pk)<3 else "prior_mountain_station_30km" if pm<30 else
                "prior_camera_75km" if ck.min()<75 else "no_matched_cell" if not len(idx) else "candidate")
        if len(idx):
            i=idx[np.argmin(near[idx]+abs(G.z.to_numpy()[idx]-z.e)/100)]
            if protect[i] and reason=="candidate":reason="protected"
        else:i=None
        row=dict(s=z.s,name=str(I.loc[I.s==z.s,"STATION NAME"].iloc[0]),lat=z.lat,lon=z.lon,e=z.e,
                 begin=z.BEGIN,end=z.END,reason=reason,distance_prior_station_km=float(np.nanmin(pk)),
                 distance_prior_camera_km=float(ck.min()),distance_prior_mountain_station_km=pm)
        X.append(row)
        if reason!="candidate":continue
        # Download all overlapping normal years; no selection on fog frequency.
        import realfog as rf
        years=list(range(max(1991,int(z.BEGIN[:4])),min(2020,int(z.END[:4]))+1))
        with ThreadPoolExecutor(8) as pool: D=[x for x in pool.map(rf.isd,[(y,z.s) for y in years]) if x is not None and len(x)]
        row["files_with_reports"]=len(D)
        if not D:row["reason"]="no_reports";continue
        d=pd.concat(D,ignore_index=True)
        for col in ["LATITUDE","LONGITUDE","ELEVATION"]:d[col]=pd.to_numeric(d[col],errors="coerce")
        valid=(km(d.LATITUDE,d.LONGITUDE,z.lat,z.lon)<=1)&(abs(d.ELEVATION-z.e)<=100)
        d=d[d.vis.notna()&valid].copy()
        if not len(d):row["reason"]="no_valid_visibility_at_site";continue
        d["jst"]=d.t+pd.Timedelta(hours=9);d["hr"]=d.jst.dt.hour;d["mon"]=d.jst.dt.month;d["year"]=d.jst.dt.year
        d=d[d.hr.isin(HOURS)&d.mon.between(5,10)].copy()
        # Same snow exclusion as historical RealFog station validation.
        ww=pd.to_numeric(d.ww,errors="coerce");aw=pd.to_numeric(d.aw,errors="coerce")
        snow=ww.isin([36,37,38,39])|ww.between(70,79)|ww.between(83,88)|aw.between(70,78)|aw.between(85,87)
        d=d[~snow].copy(); d=d[d.groupby("t").vis.transform("nunique")==1].drop_duplicates("t")
        d["seen"]=(d.vis<1000).astype(float)
        d.assign(station_name=row["name"]).to_csv(OUT/(str(z.s)+"-screened.csv.gz"),index=False)
        C=d.groupby(["mon","hr"]).agg(n=("seen","size"),years=("year","nunique"),seen=("seen","mean"))
        row["valid_reports"]=len(d);row["coverage_groups"]=len(C)
        if len(C)!=18 or C.n.min()<50 or C.years.min()<3:
            row["reason"]="insufficient_balanced_coverage";continue
        cam=100000+n;region="NEW_"+str(z.s);site=str(I.loc[I.s==z.s,"STATION NAME"].iloc[0])
        for hr in HOURS:
            g=G.iloc[i]
            q=C.xs(hr,level="hr")
            geometry.append(dict(cam=cam,h=z.e,hr=hr,site=site,region=region,lat=g.la,lon=g.lo,z=g.z,
                         baseline=B[hr//3-3,i],raw_baseline=A[hr//3-3,i],eligible=True,
                         support=1,effective_cells=1,seen=q.seen.mean(),n=int(q.n.sum()),target_type="visibility",**{k:g[k] for k in K}))
        d["cam"]=cam;station_obs.append(d[["cam","s","t","jst","hr","mon","year","vis","seen"]])
        row["reason"]="accepted";row["matched_grid_elev"]=G.z.iloc[i]
    if geometry:
        # Connected components within 75 km; count neighbouring stations once.
        u=pd.DataFrame(geometry).drop_duplicates("cam").reset_index(drop=True)
        par=list(range(len(u)))
        def root(i):
            while par[i]!=i:i=par[i]
            return i
        for i,a in u.iterrows():
            for j,b in u.iloc[:i].iterrows():
                if km(a.lat,a.lon,b.lat,b.lon)<75:par[root(i)]=root(j)
        labels={v.cam:"NEW_"+str(u.cam.iloc[root(i)]) for i,v in u.iterrows()}
        for a in geometry:a["region"]=labels[a["cam"]]
    pd.DataFrame(X).to_csv(OUT/"station_inventory.csv",index=False)
    # Independent annual benchmark. Published 2009-2019 annual mean 30%
    # (24-38% interannual range) and 2019 annual 35%, not a daytime target.
    # GSI summit coordinates; use fixed strict geometry and prior-mountain audit.
    oy_la=35+26/60+27/3600; oy_lo=139+13/60+52/3600; oy_e=1252.
    dist=km(G.la,G.lo,oy_la,oy_lo)
    ids=np.flatnonzero((dist<=.75)&(abs(G.z-oy_e)<=100)&~protect)
    pkm=km(P.lat,P.lon,oy_la,oy_lo); ckm=km(old.lat,old.lon,oy_la,oy_lo)
    oy=dict(site="Tanzawa_Oyama",latitude=oy_la,longitude=oy_lo,elevation_m=oy_e,
      annual_observed=.30,annual_2019=.35,annual_low=.24,annual_high=.38,
      source="https://waseda.repo.nii.ac.jp/record/2002460/files/Honbun-9522.pdf",
      reference="Sec 2.3.1, p.52, 2009-2019 annual mean; GSI mountain list summit coordinates",
      nearest_prior_mountain_km=float(np.nanmin(pkm[P.e>=600])),nearest_prior_camera_km=float(ckm.min()),
      geometry_candidates=int(len(ids)),status="unmatched")
    if len(ids) and pkm.min()>=3 and np.nanmin(pkm[P.e>=600])>=30 and ckm.min()>=75:
        import rasterio as rio
        i=ids[np.argmin(dist[ids]+abs(G.z.to_numpy()[ids]-oy_e)/100)]
        g=G.iloc[i]
        with rio.open(r.one("v12/**/*_fog.tif")) as f:
            rr,cc=rio.transform.rowcol(f.transform,g.lo,g.la)
            annual=float(f.read(3)[rr,cc])*1e-4
        assert 0<=annual<=1
        oy.update(status="eligible_annual_auxiliary",grid_elevation_m=float(g.z),grid_distance_km=float(dist[i]),annual_baseline=annual)
        for hr in HOURS:
            geometry.append(dict(cam=900001,h=oy_e,hr=hr,site="Tanzawa_Oyama",region="Tanzawa_Oyama",
                lat=g.la,lon=g.lo,z=g.z,baseline=B[hr//3-3,i],raw_baseline=A[hr//3-3,i],
                eligible=True,support=1,effective_cells=1,seen=np.nan,n=np.nan,target_type="annual_auxiliary",
                annual_observed=.30,annual_2019=.35,annual_baseline=annual,**{k:g[k] for k in K}))
    pd.DataFrame([oy]).to_csv(OUT/"oyama_annual_registry.csv",index=False)
    print("OYAMA",oy)
    pd.DataFrame(geometry,columns=["cam","h","hr","site","region","lat","lon","z","baseline","raw_baseline","eligible","support","effective_cells","seen","n","target_type","annual_observed","annual_2019","annual_baseline",*K]).to_csv(OUT/"new_geometry.csv",index=False)
    if station_obs:pd.concat(station_obs).to_csv(OUT/"new_observations.csv.gz",index=False)
    # Separate real published observations, NOT primary scores: their temporal
    # aggregation is incompatible with May-Oct 09/12/15.
    # Mt Oyama summit approximate location, use only as a descriptive registry.
    pd.DataFrame([
      dict(site="Tanzawa Mt Oyama summit",elevation_m=1252,source="https://waseda.repo.nii.ac.jp/record/2002460/files/Honbun-9522.pdf",reference="Table 2.1",value=.36,observed_hours=2055,definition="visibility < 1 km",status="context_only; incomplete temporal support, no synchronized raw hours"),
      dict(site="Tanzawa Mt Oyama summit",elevation_m=1252,source="https://doi.org/10.1021/es0105358",reference="Igawa et al. 2002 abstract",value=.46,observed_hours=np.nan,definition="annual camera fog fraction",status="context_only; annual not daytime warm-season"),
    ]).to_csv(OUT/"published_observation_registry.csv",index=False)
    print("MASK",pd.read_csv(OUT/"mask_counts.csv").to_string(index=False))
    print("NEW STATIONS",pd.DataFrame(X).to_string(index=False))
    # Official in situ archives that may hold observations absent from ISD.
    # Two date probes per station, not counted as a climatological validation.
    # Capture visibility-column availability without substituting RH or weather codes.
    J=[]
    for site,prec,block in [("Fujisan",50,47639),("Tsukubasan",40,47627)]:
        for y in (1995,2000):
            url=f"https://www.data.jma.go.jp/stats/etrn/view/hourly_s1.php?prec_no={prec}&block_no={block}&year={y}&month=7&day=15&view="
            rec=dict(site=site,year=y,url=url)
            try:
                resp=requests.get(url,timeout=30);rec["status"]=resp.status_code
                resp.raise_for_status();rec["visibility_column"]="視程" in resp.text
                if rec["visibility_column"]:
                    # Only source trace and public table bytes, no inferred visibility.
                    (OUT/f"jma-{site}-{y}.html").write_text(resp.text)
            except requests.RequestException as exc:rec["error"]=str(exc)[:150]
            J.append(rec)
    pd.DataFrame(J).to_csv(OUT/"jma_visibility_probe.csv",index=False)
    print("JMA PROBES",pd.DataFrame(J).to_string(index=False))
    print("NOVEL VISIBILITY ACCEPTED",sum(g.get("target_type")=="visibility" for g in geometry)//3)

def shifts(train,test,cols):
    from sklearn.linear_model import Ridge
    w=r.weights(train);x=train[cols].to_numpy(float);xt=test[cols].to_numpy(float)
    mu=np.average(x,axis=0,weights=w);sd=np.maximum(np.sqrt(np.average((x-mu)**2,axis=0,weights=w)),1e-6)
    y=r.log(train.seen.to_numpy())-r.log(train.raw_baseline.to_numpy())
    model=Ridge(alpha=4.,fit_intercept=True).fit((x-mu)/sd,y,sample_weight=w)
    return np.clip(model.predict(np.clip((xt-mu)/sd,-3,3)),-.5,.5)
def predict(train,test,mode):
    assert train.region.nunique()>=4 and not set(train.region)&set(test.region)
    q=test.copy();q["panel"]=mode
    q["training_regions"]=";".join(sorted(train.region.unique()))
    for name,cols in ARMS.items():
        shift=shifts(train,q,cols)
        # Magnitude of the modelled residual estimates regional correction need.
        # Fixed dead-zone and saturation, identical in every arm; no target labels.
        mag=pd.Series(abs(shift),index=q.index).groupby(q.region).transform("mean").to_numpy()
        gate=np.clip((mag-.10)/.30,0,1)
        for a,s in [(name+"_ungated",shift),(name,shift*gate)]:
            q[a]=np.where(q.eligible,expit(r.log(q.baseline.to_numpy())+s),q.baseline)
            assert np.array_equal(q.loc[~q.eligible,a],q.loc[~q.eligible,"baseline"])
        q["gate_"+name]=np.where(q.eligible,gate,0)
    return q
def score():
    F=pd.read_csv(OUT/"old_features.csv")
    Z=pd.read_csv(OUT/"new_geometry.csv")
    if len(Z):
        import glob
        paths=sorted(glob.glob("allwx/**/part-*.csv.gz",recursive=True));assert len(paths)==18
        W=pd.concat([pd.read_csv(p) for p in paths],ignore_index=True);assert not W.duplicated(KEY+["t"]).any()
        counts=W.groupby(KEY+["mon"]).t.nunique().groupby(level=KEY).agg(["min","size"])
        good=counts[(counts["min"]>=16)&(counts["size"]==6)].reset_index()[KEY]
        Z=Z.merge(good,on=KEY);full=Z.groupby("cam").hr.nunique();Z=Z[Z.cam.isin(full.index[full==3])]
        X=W.groupby(KEY+["mon"])[PHYS].mean().groupby(level=KEY).mean().reset_index()
        Z=Z.merge(X,on=KEY,validate="1:1")
    PS=[]
    for group in sorted(F.region.unique()):
        te=F[F.region==group].copy();tr=r.exclusion(F,te)
        PS.append(predict(tr,te,"old_LOMO"))
    H=F[F.cam.isin(r.TEST)].copy()
    PS.append(predict(r.exclusion(F,H),H,"old_fixed_holdout"))
    # Previous holdout remains outside model fitting even for genuinely new sites.
    if len(Z):
        V=Z[Z.target_type=="visibility"]
        if len(V):
            tr=r.exclusion(F[~F.cam.isin(r.TEST)],pd.concat([V,H],ignore_index=True))
            if tr.region.nunique()>=4:PS.append(predict(tr,V,"new_visibility"))
        Y=Z[Z.target_type=="annual_auxiliary"]
        if len(Y):
            tr=r.exclusion(F[~F.cam.isin(r.TEST)],pd.concat([Y,H],ignore_index=True))
            if tr.region.nunique()>=4:
                Q=predict(tr,Y,"annual_auxiliary")
                annual_rows=[]
                for site,g in Q.groupby("site"):
                    # Only 3 of 8 warm-season hours change, half of the year.
                    # This is an annual product-consistent partial correction;
                    # no extrapolation to other hours/seasons.
                    a0=g.annual_baseline.iloc[0]; obs=g.annual_observed.iloc[0]
                    for k in ["baseline",*ARMS,*[k+"_ungated" for k in ARMS]]:
                        a=a0+float((g[k]-g.baseline).sum())/16
                        annual_rows.append(dict(site=site,arm=k,annual_obs=obs,annual_prediction=a,
                            annual_error_pp=100*abs(a-obs),annual_error_2019_pp=100*abs(a-g.annual_2019.iloc[0]),
                            annual_delta_pp=100*(a-a0),training_regions=g.training_regions.iloc[0]))
                pd.DataFrame(annual_rows).to_csv(OUT/"annual_auxiliary_scores.csv",index=False)
                Q.to_csv(OUT/"annual_auxiliary_hour_predictions.csv",index=False)
                print("ANNUAL AUXILIARY (not adoption panel)",pd.DataFrame(annual_rows).to_string(index=False))
    P=pd.concat(PS,ignore_index=True);P.to_csv(OUT/"predictions.csv",index=False)
    cols=["baseline",*ARMS,*[x+"_ungated" for x in ARMS]]
    E=P[P.eligible].copy()
    E[cols]=100*abs(E[cols].sub(E.seen,axis=0))
    S=E.groupby(["panel","region","site"],as_index=False)[cols].mean()
    R=S.groupby(["panel","region"],as_index=False)[cols].mean()
    T=R.groupby("panel")[cols].mean();T.to_csv(OUT/"panel_mae_pp.csv")
    S.to_csv(OUT/"site_mae_pp.csv",index=False);R.to_csv(OUT/"region_mae_pp.csv",index=False)
    new=R[R.panel=="new_visibility"]
    gates=dict(new_regions=int(len(new)),new_at_least_3=bool(len(new)>=3),
               beats_elevation_10pct=bool(len(new) and new.physical.mean()<=.9*new.elev.mean()),
               beats_v12=bool(len(new) and new.physical.mean()<new.baseline.mean()),
               majority=bool(len(new) and (new.physical<new.elev).mean()>.5),
               tateyama_noninferior=bool((S[(S.panel=="old_fixed_holdout")&(S.site=="Tateyama")].physical<=S[(S.panel=="old_fixed_holdout")&(S.site=="Tateyama")].baseline+.1).all() and len(S[(S.panel=="old_fixed_holdout")&(S.site=="Tateyama")])==1))
    gates["adopt"]=all(gates[k] for k in gates if k!="new_regions")
    gates["release_modified"]=False
    (OUT/"decision.json").write_text(json.dumps(gates,indent=2))
    print(T.round(3).to_string());print(json.dumps(gates,indent=2))

if __name__=="__main__":
    if sys.argv[1]=="prepare":prepare()
    elif sys.argv[1]=="score":score()
    else:raise ValueError(sys.argv)
