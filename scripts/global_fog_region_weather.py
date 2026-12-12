"""Observed multi-year station fog cohort, deliberately not wall-to-wall maps."""
import argparse,concurrent.futures,io,json,pathlib
import numpy as np
import pandas as pd
from kiri.global_fog_regions import REGIONS,YEARS,select_sites
from scripts.global_visibility import session,get,inventory,process,HISTORY
from scripts.japan_inverse_station_audit import rate

def plan(out):
    out=pathlib.Path(out);out.mkdir(parents=True,exist_ok=True)
    s=session();ids={k.split("/")[-1].split(".")[0] for k in inventory(s)}
    h=pd.read_csv(io.StringIO(get(s,HISTORY).text),dtype=str)
    need={"USAF","WBAN","LAT","LON","ELEV(M)","BEGIN","END"}
    if not need<=set(h):raise ValueError("station history fields missing")
    h["station"]=h.USAF.str.zfill(6)+h.WBAN.str.zfill(5)
    for c in ("LAT","LON","ELEV(M)","BEGIN","END"):h[c]=pd.to_numeric(h[c],errors="coerce")
    h=h[h.station.isin(ids)&(h.BEGIN<=20241231)&(h.END>=20240101)].copy()
    h=h.rename(columns={"LAT":"lat","LON":"lon","ELEV(M)":"elevation"})
    # Conflicting location history is not silently collapsed.
    def stable(g):
        a=g[["lat","lon","elevation"]]
        return a.notna().all(axis=None) and (a.max()-a.min()).le([.02,.02,50]).all()
    dup=h[h.station.duplicated(keep=False)]
    bad={k for k,g in dup.groupby("station") if not stable(g)}
    h=h[~h.station.isin(bad)].drop_duplicates("station")[["station","lat","lon","elevation"]]
    summary=[]
    for region in REGIONS:
        q=select_sites(h,region)
        q.to_csv(out/(region+".csv"),index=False)
        r=dict(region=region,selected=len(q),strata=int(q.stratum.nunique()),bounds=list(REGIONS[region]))
        summary.append(r);print("GLOBAL_REGION_PLAN "+json.dumps(r),flush=True)
    (out/"plan.json").write_text(json.dumps(dict(status="metadata_only_frozen_station_plan",regions=summary,years=YEARS),indent=2))

def one(s,year):
    r=dict(station=s.station,year=year,status="blocked",downloaded=False,rate=None,explicit_rate=None)
    try:
        d,m=process((f"{year}/{s.station}.csv","global_region"),year=year)
        r.update(downloaded=True,raw_rows=m["raw_rows"])
        if d.STATION.nunique()!=1 or str(d.STATION.iloc[0])!=s.station:return dict(r,reason="station_identity")
        for col,x,tol in (("LATITUDE",s.lat,.02),("LONGITUDE",s.lon,.02),("ELEVATION",s.elevation,50)):
            v=d[col].dropna()
            if not len(v) or np.max(abs(v-x))>tol:return dict(r,reason="station_geometry")
        a=d.set_index("slot").sort_index()
        if a.index.has_duplicates:raise ValueError("duplicate station-hour")
        cal=pd.date_range(f"{year}-01-01",f"{year+1}-01-01",freq="6h",inclusive="left",tz="UTC")
        u=rate(a.fog.astype(float),cal)
        v=rate(a.fog.astype(float).where(a.fog.eq(1)|a.weather_code_available),cal)
        r.update(u);r.update(explicit_rate=v["rate"],explicit_coverage=v["coverage"])
        return dict(r,status="supported" if u["rate"] is not None else "blocked",
            reason="" if u["rate"] is not None else "calendar_support")
    except Exception as ex:return dict(r,reason="source_or_parse",error=repr(ex))

def run(planroot,region,out):
    out=pathlib.Path(out);out.mkdir(parents=True,exist_ok=True)
    d=pd.read_csv(pathlib.Path(planroot)/(region+".csv"),dtype={"station":str})
    jobs=[(s,y) for s in d.itertuples(index=False) for y in YEARS]
    if not jobs:
        d["fog"]=np.nan;d["years_supported"]=0
        d.to_csv(out/"stations.csv",index=False)
        print("GLOBAL_WEATHER "+json.dumps(dict(region=region,selected=0,supported=0)),flush=True);return
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
        rows=list(ex.map(lambda x:one(*x),jobs))
    q=pd.DataFrame(rows)
    if len(q)!=len(jobs) or q.duplicated(["station","year"]).any():raise ValueError("station-year keys")
    wide=q.pivot(index="station",columns="year",values="rate").reindex(columns=YEARS)
    wide.columns=[str(y) for y in wide.columns]
    wide["years_supported"]=wide.notna().sum(axis=1)
    wide["fog"]=wide[[str(y) for y in YEARS]].mean(axis=1)
    wide["fog"]=wide.fog.where(wide.years_supported.ge(3))
    wide["fog_4years"]=wide.fog.where(wide.years_supported.eq(4))
    wide["fog_year_sd"]=wide[[str(y) for y in YEARS]].std(axis=1).where(wide.years_supported.ge(3))
    d=d.merge(wide.reset_index(),on="station",validate="one_to_one")
    d.to_csv(out/"stations.csv",index=False);q.to_csv(out/"station_year_ledger.csv",index=False)
    z=d.fog.dropna()
    r=dict(region=region,selected=len(d),planned_years=len(q),downloaded=int(q.downloaded.sum()),
        supported_years=int(q.status.eq("supported").sum()),supported=len(z),
        positive_sites=int(z.gt(0).sum()),complete4=int(d.fog_4years.notna().sum()),
        fog_rate_quantiles=z.quantile([0,.25,.5,.75,1]).tolist() if len(z) else None,
        explicit_supported_years=int(q.explicit_rate.notna().sum()),
        warning="2021–24 four/day historical visibility-defined label rate, >=3 supported years; not full-hour exposure, mountain fog or independent explicit-code negative validation.")
    (out/"summary.json").write_text(json.dumps(r,indent=2,allow_nan=False));print("GLOBAL_WEATHER "+json.dumps(r,allow_nan=False),flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--plan",action="store_true");p.add_argument("--plan-root");p.add_argument("--region",choices=REGIONS);p.add_argument("--out",required=True);a=p.parse_args()
    if a.plan:plan(a.out)
    else:run(a.plan_root,a.region,a.out)
