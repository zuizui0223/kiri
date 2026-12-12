"""Independent observation target at ISD stations; no land-area fog calibration."""
import argparse,concurrent.futures,io,json,pathlib
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score
from kiri.japan_inverse_support import W,E,S,N,query_columns
from scripts.global_visibility import inventory,session,get,process,HISTORY

YEAR=2024
ANNUAL=pd.date_range("2024-01-01","2025-01-01",freq="6h",inclusive="left",tz="UTC")
SPARSE=ANNUAL[ANNUAL.day==1]

def plan():
    s=session()
    keys=inventory(s)
    ids={k.split("/")[-1].split(".")[0]:k for k in keys}
    h=pd.read_csv(io.StringIO(get(s,HISTORY).text),dtype=str)
    need={"USAF","WBAN","CTRY","LAT","LON","BEGIN","END"}
    if not need<=set(h):raise ValueError("station metadata schema")
    h["id"]=h.USAF.str.zfill(6)+h.WBAN.str.zfill(5)
    for k in ("LAT","LON","BEGIN","END"):h[k]=pd.to_numeric(h[k],errors="coerce")
    h=h[h.CTRY.isin(["JA","JP"])&h.id.isin(ids)&h.LAT.between(S,N)&h.LON.between(W,E)&
        (h.BEGIN<=20241231)&(h.END>=20240101)].drop_duplicates("id")
    if len(h)<20 or len(h)>500:raise ValueError("unexpected Japan station inventory")
    return [(ids[i],"Japan") for i in sorted(h.id)]

def rate(y,schedule):
    a=y.reindex(schedule)
    cover=float(a.notna().mean())
    by_hour=[float(a[a.index.hour==hour].notna().mean()) for hour in (0,6,12,18)]
    by_season=[float(a[a.index.month.isin(m)].notna().mean()) for m in ((12,1,2),(3,4,5),(6,7,8),(9,10,11))]
    ok=cover>=.8 and min(by_hour+by_season)>=.75
    return dict(coverage=cover,labelled=int(a.notna().sum()),positive=int(a.eq(1).sum()),
        rate=float(a.mean()) if ok else None,lower=float(a.eq(1).mean()),
        upper=float((a.eq(1)|a.isna()).mean()),min_stratum_coverage=min(by_hour+by_season))

def summarize_station(d):
    if not len(d) or d.STATION.nunique()!=1:return None,None
    for k,tol in (("LATITUDE",.02),("LONGITUDE",.02),("ELEVATION",50)):
        a=d[k].dropna()
        if not len(a) or a.max()-a.min()>tol:return None,None
    pos=dict(station=str(d.STATION.iloc[0]),lat=float(d.LATITUDE.median()),
        lon=float(d.LONGITUDE.median()),elevation=float(d.ELEVATION.median()))
    if not (S<=pos["lat"]<=N and W<=pos["lon"]<=E and -100<=pos["elevation"]<=4000):return None,None
    q=d.set_index("slot").sort_index()
    if q.index.has_duplicates:raise ValueError("duplicate station slot")
    y=q.fog.astype(float)
    strict=y.where(y.eq(1)|q.weather_code_available)
    ar=rate(y,ANNUAL);sr=rate(y,SPARSE);er=rate(strict,ANNUAL)
    for prefix,info in (("annual",ar),("sampled_obs",sr),("explicit_annual",er)):
        pos.update({prefix+"_"+k:v for k,v in info.items()})
    return pos,y.reindex(SPARSE)

def corr(x,y,min_n=20):
    good=np.isfinite(x)&np.isfinite(y)
    a,b=np.asarray(x)[good],np.asarray(y)[good]
    r=dict(n=len(a),positive_observed=int((b>0).sum()))
    if len(a)>=min_n and (b>0).sum()>=5 and np.std(a)>0 and np.std(b)>0:
        r["rho"]=float(spearmanr(a,b).statistic)
    else:r["rho"]=None
    return r

def run(root,out):
    import xarray as xr
    out=pathlib.Path(out);out.mkdir(parents=True,exist_ok=True)
    paths=list(pathlib.Path(root).rglob("japan_sampled_profiles.nc"))
    if len(paths)!=1:raise ValueError("pinned archive")
    jobs=plan();ledger=[];stations=[];obs=[]
    (out/"station_plan.json").write_text(json.dumps(jobs,indent=2))
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
        tasks={ex.submit(process,j):j for j in jobs}
        for task in concurrent.futures.as_completed(tasks):
            key,_=tasks[task]
            try:
                d,m=task.result();pos,y=summarize_station(d)
                m["stable_station_coordinates"]=pos is not None
                if pos is not None:stations.append(pos);obs.append(y.to_numpy(float))
            except Exception as e:m=dict(key=key,status="failed",error=repr(e))
            ledger.append(m)
    pd.DataFrame(ledger).to_csv(out/"station_ledger.csv",index=False)
    if not stations:raise RuntimeError("no stable station observations")
    q=pd.DataFrame(stations);Y=np.stack(obs,axis=1)
    with xr.open_dataset(paths[0]) as d:
        if not pd.DatetimeIndex(d.time.values).equals(SPARSE.tz_localize(None)):raise ValueError("schedule mismatch")
        if d.attrs.get("status")!="sampled_ERA5_model_liquid_diagnostic_not_fog_climatology":raise ValueError("wrong source")
        lat,lon=d.lat.values,d.lon.values
        iy=np.argmin(abs(q.lat.to_numpy()[:,None]-lat[None,:]),axis=1)
        ix=np.argmin(abs(q.lon.to_numpy()[:,None]-lon[None,:]),axis=1)
        if (abs(q.lat-lat[iy])>.125001).any() or (abs(q.lon-lon[ix])>.125001).any():raise ValueError("station native support")
        q["native_id"]=[f"{a}:{b}" for a,b in zip(iy,ix)]
        L=[];C=[]
        for i in range(len(SPARSE)):
            def ar(k):return d[k].isel(time=i).transpose("hybrid","lat","lon").values[:,iy,ix]
            h=ar("height_gpm");z=q.elevation.to_numpy()+.2
            a=query_columns(h,ar("gridmean_lwc_g_m3"),z)
            b=query_columns(h,ar("total_cloud_fraction"),z)
            good=np.isfinite(a)&(a>=0)&np.isfinite(b)&(b>=0)&(b<=1)
            L.append(np.where(good,a,np.nan));C.append(np.where(good,b,np.nan))
    L=np.stack(L);C=np.stack(C)
    valid=np.isfinite(L);count=valid.sum(axis=0)
    q["model_coverage"]=count/48.
    q["model_proxy"]=np.divide((L>=.01).sum(axis=0),count,out=np.full(len(q),np.nan),where=count>0)
    q["model_cloud"]=np.divide(np.nansum(C,axis=0),count,out=np.full(len(q),np.nan),where=count>0)
    q.loc[q.model_coverage<.8,["model_proxy","model_cloud"]]=np.nan
    q.to_csv(out/"station_rates.csv",index=False)
    q2=q.dropna(subset=["annual_rate","model_proxy"])
    native=q2.groupby("native_id")[["annual_rate","model_proxy","model_cloud"]].mean()
    m=np.isfinite(L)&np.isfinite(Y)
    yy=Y[m];ll=L[m]
    paired=dict(n=len(yy),fog=int((yy==1).sum()),nonfog=int((yy==0).sum()),
        stations=int(m.any(axis=0).sum()),positive_stations=int((m&(Y==1)).any(axis=0).sum()),
        auc=None)
    if min(paired["fog"],paired["nonfog"])>=30 and paired["positive_stations"]>=5:
        paired["auc"]=float(roc_auc_score(yy,ll))
    report=dict(status="station_observation_proxy_audit_not_land_calibration",planned=len(jobs),
        successful=sum(r.get("status")=="ok" for r in ledger),stable_sites=len(q),
        annual_supported=int(q.annual_rate.notna().sum()),explicit_annual_supported=int(q.explicit_annual_rate.notna().sum()),
        sparse_obs_supported=int(q.sampled_obs_rate.notna().sum()),model_supported=int(q.model_proxy.notna().sum()),
        annual_positive_sites=int((q.annual_rate.fillna(0)>0).sum()),annual_matched_model_sites=len(q2),
        annual_vs_sparse_obs=corr(q.sampled_obs_rate.to_numpy(float),q.annual_rate.to_numpy(float)),
        annual_vs_liquid=corr(q.model_proxy.to_numpy(float),q.annual_rate.to_numpy(float)),
        annual_vs_cloud=corr(q.model_cloud.to_numpy(float),q.annual_rate.to_numpy(float)),
        native_annual_vs_liquid=corr(native.model_proxy.to_numpy(float),native.annual_rate.to_numpy(float)),
        native_annual_vs_cloud=corr(native.model_cloud.to_numpy(float),native.annual_rate.to_numpy(float)),
        paired_slots=paired,
        warning="Visibility-defined fog target, routine reports at 00/06/12/18 UTC, labelled-rate not all hours. Historical negatives do not require explicit weather code; sensitivity reported separately. Station elevation, not mountain cell; model liquid threshold is not calibrated probability. ERA5 may assimilate station meteorology. No causal, spatial-independence or national mountain validation claim.")
    (out/"summary.json").write_text(json.dumps(report,indent=2,allow_nan=False))
    print("STATION_SUMMARY "+json.dumps(report,allow_nan=False),flush=True)
    if report["successful"]<.8*len(jobs):raise RuntimeError("incomplete station acquisition")

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--profiles",required=True);p.add_argument("--out",required=True);a=p.parse_args();run(a.profiles,a.out)
