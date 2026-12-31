"""RF32: locked RF31b contact gate; observation-period ERA5, eight JST bins.
No releases are written. All observations are external aggregate checks.
"""
import sys,json,glob,time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.linear_model import Ridge
import rf28_physical_transfer as r
import rf30_protected_gate as p
import rf31_subgrid_cloud as a
import realfog as core
import realfog_fit2 as core2
import realfog6 as core6

OUT=Path("rf32");OUT.mkdir(exist_ok=True)
HOURS=list(range(0,24,3))
EXPERTS={"coarse_elevation":["z_coarse"],"subgrid_elevation":a.arms()["elevation_subgrid"],
         "cloud_only":["native_contact","native_base_gap","native_top_gap"]}
ARMS=["period_coarse","native_direct",*EXPERTS,"switch_contact","warm_day_only"]
def schedule():
    rows=[]
    ak=pd.DataFrame(a.AKAGI_YEARS,columns=["year","start","end","total_h","total_min","fog_h","fog_min"])
    ak["total_hours"]=ak.total_h+ak.total_min/60;ak["fog_hours"]=ak.fog_h+ak.fog_min/60
    intervals=[("Tanzawa_Oyama",y,f"{y}-01-01",f"{y}-12-31",1.) for y in range(2009,2020)]
    intervals += [("Akagi",x.year,f"{x.year}-{x.start}",f"{x.year}-{x.end}",x.total_hours) for x in ak.itertuples()]
    for site,y,start,end,total in intervals:
        dates=pd.date_range(start,end,freq="D")
        for mon in sorted(set(dates.month)):
            d=dates[dates.month==mon];n=len(d);draws=min(n,2)
            for k,hr in enumerate(HOURS):
                offset=(y*7+mon*11+k*13)%n
                idx=[offset] if draws==1 else [offset,(offset+min(17,n-1))%n]
                for draw,i in enumerate(idx):
                    jst=d[i]+pd.Timedelta(hours=hr)
                    rows.append(dict(site=site,year=y,month=mon,hour=hr,season="warm" if 5<=mon<=10 else "cold",
                        draw=draw,t=(jst-pd.Timedelta(hours=9)).isoformat(),weight=total*n/len(dates)/len(HOURS)/draws))
    D=pd.DataFrame(rows)
    assert not D.duplicated(["site","t"]).any()
    for site,g in D.groupby("site"):
        assert set(g.hour)==set(HOURS)
        assert np.isclose(g.weight.sum(),11 if site=="Tanzawa_Oyama" else ak.total_hours.sum())
    return D,ak
def coef(train,cols):
    w=r.weights(train);x=train[cols].to_numpy(float)
    target=r.log(train.seen.to_numpy())-r.log(train.raw_baseline.to_numpy())
    mu=np.average(x,axis=0,weights=w)
    sd=np.maximum(np.sqrt(np.average((x-mu)**2,axis=0,weights=w)),1e-6)
    m=Ridge(alpha=4).fit((x-mu)/sd,target,sample_weight=w)
    return dict(cols=cols,mu=mu.tolist(),sd=sd.tolist(),coef=m.coef_.tolist(),intercept=float(m.intercept_))
def shift(D,m):
    x=D[m["cols"]].to_numpy(float)
    return np.clip(np.clip((x-m["mu"])/m["sd"],-3,3)@m["coef"]+m["intercept"],-.5,.5)
def gate(D):
    return np.clip(D.native_contact.to_numpy()/np.maximum(1-D.native_no_layer.to_numpy(),1e-6),0,1)
def prepare():
    D=pd.read_csv(r.one("input/**/features.csv"))
    V=pd.read_csv(r.one("previous/**/external_aggregate_scores.csv"))
    A=pd.read_csv(r.one("geom/**/observation_support_audit.csv"))
    F=D[D.kind=="camera"];H=F[F.cam.isin(r.TEST)]
    G,_,_,method=p.mapdata()
    coefficients={};geoms=[];replay=[]
    for site,Q in D[D.kind.isin(["annual_visibility","seasonal_sensor"])].groupby("site"):
        tr=r.exclusion(F[~F.cam.isin(r.TEST)],pd.concat([Q,H],ignore_index=True))
        assert tr.region.nunique()>=4 and Q.eligible.all()
        assert not set(tr.region)&set(Q.region)
        coefficients[site]={name:coef(tr,cols) for name,cols in EXPERTS.items()}
        q=Q.iloc[0];obs=A[A.site==site].iloc[0];i=int(obs.cell);g=G.iloc[i]
        assert abs(g.la-obs.coarse_lat)<1e-7 and abs(g.lo-obs.coarse_lon)<1e-7 and abs(g.z-q.z_coarse)<1e-4
        assert method[i]==1
        for cam in p.PROTECTED:
            loc=F[F.cam==cam].iloc[0]
            assert p.km(g.la,g.lo,loc.lat,loc.lon)>5
        row=dict(site=site,lat=q.lat,lon=q.lon,cell=i,coarse_lat=g.la,coarse_lon=g.lo,z_native=q.z_native,
            z_coarse=q.z_coarse,dz=q.dz,subgrid_sd=q.subgrid_sd,dem_native_z=obs.native_z,zm=g.zm,zlo=g.zlo,zhi=g.zhi,
            elev=g.elev,above=g.above,pos=g.pos,normal_released=q.benchmark_baseline,
            training_regions=";".join(sorted(tr.region.unique())),method=int(method[i]))
        row.update({f"k{k}":float(g[f"k{k}"]) for k in range(18)})
        geoms.append(row)
        P={name:expit(r.log(Q.baseline.to_numpy())+shift(Q,m)) for name,m in coefficients[site].items()}
        w=gate(Q);P["switch_contact"]=(1-w)*P["subgrid_elevation"]+w*P["cloud_only"]
        for name,x in P.items():
            orig={"coarse_elevation":"elevation_coarse","subgrid_elevation":"elevation_subgrid"}.get(name,name)
            pred=q.benchmark_baseline+np.sum(x-Q.baseline.to_numpy())*q.benchmark_weight
            old=V[(V.site==site)&(V.model==orig)] if "model" in V else V[(V.site==site)&(V.arm==orig)]
            # Read actual named column from output rather than assume order.
            assert len(old)==1,(site,orig,V.columns.tolist())
            v=float(old.iloc[0]["pred"])
            assert abs(pred-v)<2e-8,(site,name,pred,v)
            replay.append(dict(site=site,arm=name,previous=v,replay=pred))
    pd.DataFrame(geoms).to_csv(OUT/"geometry.csv",index=False)
    pd.DataFrame(replay).to_csv(OUT/"frozen_rf31b_replay.csv",index=False)
    (OUT/"coefficients.json").write_text(json.dumps(coefficients,indent=2))
    S,ak=schedule();S.to_csv(OUT/"schedule.csv",index=False);ak.to_csv(OUT/"akagi_observations.csv",index=False)
    print("RF32 schedule",len(S),"unique UTC timestamps",S.t.nunique(),S.groupby("site").size().to_dict(),flush=True)
    print("RF32 protected map 344609 cells; 1789 corrections preserved; both sites eligible")
def setup_model():
    import joblib
    # The v1.1 national map was generated with Stage 3 wind terrain columns.
    core2.COL["ET"]=core2.ERA+core2.TER+["lift","rise"]
    M=joblib.load(r.one("frozen/**/models.joblib"))
    assert set(M)==set(core2.MODELS)
    for (n,_),m in M.items():assert m.n_features_in_==len(core2.COL[n])
    return M
def coarse_prob(V,g,M,native=False):
    # Match realfog6.natmap interpolation, original model feature order and ramp.
    y,x=(V["lat"][0]-g.coarse_lat)*4,(g.coarse_lon-V["lon"][0])*4
    i,j=int(np.floor(y)),int(np.floor(x));fy,fx=np.float32(y-i),np.float32(x-j)
    W=[(i,j,(1-fy)*(1-fx)),(i,j+1,(1-fy)*fx),(i+1,j,fy*(1-fx)),(i+1,j+1,fy*fx)]
    Y={}
    for key in [*core.SL,*core.PL]:
        q=V[key]
        if key=="cbh":q=np.nan_to_num(q,nan=9e3)
        value=sum(q[...,u,v]*w for u,v,w in W)
        Y["e_"+key]=np.expand_dims(value,0)
    z=np.array([g.z_native if native else g.z_coarse],float)
    f=core2.era(Y,z)
    D=pd.DataFrame({k:np.asarray(v,np.float32) for k,v in f.items()})
    if native:
        D["elev"],D["above"],D["pos"]=z/1000,(z-g.zm)/1000,(z-g.zlo)/max(g.zhi-g.zlo,1)
    else:D["elev"],D["above"],D["pos"]=g.elev,g.above,g.pos
    K=np.array([[getattr(g,f"k{k}") for k in range(18)]],np.float32)
    D["lift"],D["rise"]=core2.wind(D.u.to_numpy(float),D.v.to_numpy(float),K[:,:16],K[:,16],K[:,17],z)
    if not np.isfinite(D[core2.COL["ET"]].to_numpy()).all():raise ValueError("core features nonfinite")
    P=core2.ens(M,D).astype(np.float32)
    return float(core6.si(core6.lo(P)+core6.ramp(z,"c").astype(np.float32))[0])
def weather(part,n):
    import xarray as xr
    S=pd.read_csv("prep/schedule.csv");G=pd.read_csv("prep/geometry.csv").set_index("site")
    M=setup_model()
    ds=xr.open_zarr(r.ERA,chunks=None,storage_options={"token":"anon"})
    lat,lon=ds.latitude.values,ds.longitude.values
    bi=np.flatnonzero((lat>=35.25)&(lat<=36.75));bj=np.flatnonzero((lon>=139)&(lon<=139.5))
    bi,bj=slice(bi[0],bi[-1]+1),slice(bj[0],bj[-1]+1)
    la,lo=lat[bi],lon[bj]
    lv=[list(ds.level.values).index(v) for v in core.LV]
    variables={**core.SL,**core.PL}
    def read(ts,k):
        for attempt in range(4):
            try:
                x=ds[variables[k]].sel(time=np.datetime64(ts)).isel(latitude=bi,longitude=bj)
                if k in core.PL:x=x.isel(level=lv).transpose("level","latitude","longitude")
                else:x=x.transpose("latitude","longitude")
                return k,np.asarray(x.values,np.float32)
            except Exception as e:
                print("retry",ts,k,attempt,str(e)[:100],flush=True);time.sleep(2**attempt)
        raise RuntimeError(f"Missing ERA5 {ts} {k}")
    T=sorted(S.t.unique())[part::n];out=[]
    with ThreadPoolExecutor(8) as pool:
        for j,ts in enumerate(T):
            V=dict(pool.map(lambda k:read(ts,k),variables));V.update(lat=la,lon=lo)
            for row in S[S.t==ts].itertuples():
                g=G.loc[row.site];i,jj=np.argmin(abs(la-g.lat)),np.argmin(abs(lo-g.lon))
                # RF31 geometry used nearest weather column and rounded 25 m point height.
                L=a.cloud_layers(V["z"][::-1,i,jj],V["cc"][::-1,i,jj],V["lw"][::-1,i,jj],float(V["sp"][i,jj]))
                h=25*round(g.z_native/25)
                C=a.layer_stats([h],L)[0]
                rec=dict(site=row.site,t=ts,period_coarse=coarse_prob(V,g,M),native_direct=coarse_prob(V,g,M,True))
                rec.update({"native_"+k:float(v) for k,v in zip(a.CLOUD,C)})
                out.append(rec)
            if j%5==0 or j==len(T)-1:print("RF32 ERA",part,j+1,"/",len(T),ts,flush=True)
    Path("wx").mkdir(exist_ok=True)
    pd.DataFrame(out).to_csv(f"wx/part-{part:02}.csv.gz",index=False)
def weighted(x,cols):
    return {k:float(np.average(x[k],weights=x.weight)) for k in cols}
def predict_groups(D,G,coeff):
    # Frozen experts were trained on warm-season hour means, not single weather
    # observations. Transfer to comparable season/hour means, then apply the
    # fixed shifts to each year-season-hour coarse probability.
    cols=["period_coarse","native_direct"]+["native_"+k for k in a.CLOUD]
    C=[]
    for (site,season,hour),x in D.groupby(["site","season","hour"]):
        C.append(dict(site=site,season=season,hour=hour,**weighted(x,cols)))
    C=pd.DataFrame(C).merge(G,on="site",validate="m:1")
    P=[]
    for site,x in C.groupby("site"):
        x=x.copy()
        for name,m in coeff[site].items():x["shift_"+name]=shift(x,m)
        x["gate"]=gate(x)
        P.append(x)
    C=pd.concat(P,ignore_index=True)
    X=[]
    for (site,year,season,hour),x in D.groupby(["site","year","season","hour"]):
        X.append(dict(site=site,year=year,season=season,hour=hour,weight=x.weight.sum(),n=len(x),**weighted(x,cols)))
    X=pd.DataFrame(X).merge(C[["site","season","hour","gate",*["shift_"+k for k in EXPERTS]]],on=["site","season","hour"],validate="m:1")
    for name in EXPERTS:X[name]=expit(r.log(X.period_coarse.to_numpy())+X["shift_"+name])
    X["switch_contact"]=(1-X.gate)*X.subgrid_elevation+X.gate*X.cloud_only
    X["warm_day_only"]=np.where((X.season=="warm")&X.hour.isin([9,12,15]),X.switch_contact,X.period_coarse)
    return X,C
def score():
    S=pd.read_csv("prep/schedule.csv");G=pd.read_csv("prep/geometry.csv")
    ak=pd.read_csv("prep/akagi_observations.csv");coeff=json.loads(Path("prep/coefficients.json").read_text())
    files=sorted(glob.glob("allwx/**/part-*.csv.gz",recursive=True));assert len(files)==32,len(files)
    W=pd.concat([pd.read_csv(x) for x in files],ignore_index=True)
    D=S.merge(W,on=["site","t"],how="left",validate="1:1",indicator=True)
    assert len(D)==len(S)==len(W) and (D._merge=="both").all()
    assert np.isfinite(D[["period_coarse","native_direct"]+["native_"+k for k in a.CLOUD]]).all().all()
    D.drop(columns="_merge").to_csv(OUT/"sampled_period_predictions.csv.gz",index=False)
    X,C=predict_groups(D,G,coeff)
    X.to_csv(OUT/"year_season_hour_predictions.csv",index=False)
    C.to_csv(OUT/"site_season_hour_features_and_gate.csv",index=False)
    Q=[]
    def row(site,period,x,obs,kind,draw="both"):
        for name,v in weighted(x,ARMS).items():
            Q.append(dict(site=site,period=period,draw=draw,kind=kind,arm=name,observed=obs,predicted=v,error_pp=100*(v-obs),abs_error_pp=100*abs(v-obs),sample_rows=int(x.n.sum())))
    for draw in ["both",0,1]:
        if draw=="both":Y=X
        else:
            two=D.groupby(["site","year","month","hour"]).draw.transform("size")==2
            Z=D[(D.draw==draw)|~two].copy();Z.loc[two.loc[Z.index],"weight"]*=2
            Y,_=predict_groups(Z,G,coeff)
        oy=Y[Y.site=="Tanzawa_Oyama"];aa=Y[Y.site=="Akagi"]
        row("Tanzawa_Oyama","2009-2019",oy,.30,"annual visibility",draw)
        row("Tanzawa_Oyama","2019",oy[oy.year==2019],.35,"annual visibility",draw)
        row("Akagi","2009-2016",aa,ak.fog_hours.sum()/ak.total_hours.sum(),"fog sensor; survey windows",draw)
        for z in ak.itertuples():
            row("Akagi",str(z.year),aa[aa.year==z.year],z.fog_hours/z.total_hours,"fog sensor; survey windows",draw)
    Z=pd.DataFrame(Q)
    Z.to_csv(OUT/"period_matched_scores.csv",index=False)
    main=Z[(Z.draw=="both")&Z.period.isin(["2009-2019","2009-2016"])].copy()
    normal=G[["site","normal_released"]].merge(main[main.arm=="period_coarse"][["site","observed"]],on="site")
    normal["normal_abs_error_pp"]=100*abs(normal.normal_released-normal.observed)
    normal.to_csv(OUT/"released_unmatched_normal_reference.csv",index=False)
    annual=Z[(Z.site=="Akagi")&(Z.draw=="both")&Z.period.str.fullmatch(r"\d{4}")]
    summary=annual.groupby("arm").agg(mae_pp=("abs_error_pp","mean"),rmse_pp=("error_pp",lambda v:float(np.sqrt(np.mean(v**2)))),bias_pp=("error_pp","mean")).reset_index()
    summary.to_csv(OUT/"akagi_annual_error.csv",index=False)
    main.to_csv(OUT/"primary_scores.csv",index=False)
    decision=dict(release_modified=False,matched_all_schedule_rows=len(D),missing=0,
        observation_definitions="Oyama annual visibility; Akagi sensor, yearly downtime timing unknown",
        transfer="fixed warm-season daylight RF31b coefficients; all season/hour extrapolation; no target fitting",
        timing="two deterministic days per local month and 3-hour bin; matched survey windows",
        recommendation="research only: aggregate checks cannot validate night/season-specific occurrence",
        switch_improves_both_vs_coarse=bool(all(main.pivot(index="site",columns="arm",values="abs_error_pp").eval("switch_contact < period_coarse"))),
        switch_improves_both_vs_subgrid=bool(all(main.pivot(index="site",columns="arm",values="abs_error_pp").eval("switch_contact < subgrid_elevation"))))
    (OUT/"decision.json").write_text(json.dumps(decision,indent=2))
    print(main[["site","arm","observed","predicted","abs_error_pp"]].round(4).to_string(index=False),flush=True)
    print(summary.round(3).to_string(index=False),flush=True)
    print(json.dumps(decision,indent=2),flush=True)
def selftest():
    S,ak=schedule();assert len(S[S.site=="Tanzawa_Oyama"])==2112
    assert set(S.hour)==set(HOURS)
    assert len(S[S.site=="Akagi"])>800
    Q=pd.DataFrame(dict(native_contact=[0,.3,.7],native_no_layer=[1,.4,.3]))
    assert np.allclose(gate(Q),[0,.5,1])
    print("RF32 selftest",len(S),S.t.nunique(),flush=True)
if __name__=="__main__":
    mode=sys.argv[1]
    if mode=="weather":weather(int(sys.argv[2]),int(sys.argv[3]))
    else:globals()[mode]()
