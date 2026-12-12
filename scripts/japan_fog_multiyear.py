"""Fixed 2024 station cohort; fresh 2021/22/23/25 observed exposure.
No model refit or weather-outcome-based station selection.
"""
import argparse,concurrent.futures,json,pathlib
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from scripts.global_visibility import process
from scripts.japan_inverse_station_audit import rate

YEARS=(2021,2022,2023,2025)

def cohort(path):
    d=pd.read_csv(path,dtype={"station":str})
    d=d[d.annual_rate.notna()&d.annual_coverage.ge(.8)&d.annual_min_stratum_coverage.ge(.75)].copy()
    if len(d)!=104 or d.station.duplicated().any() or not d.station.str.fullmatch(r"\d{11}").all():
        raise ValueError("wrong pinned 104 stations")
    return d

def station_year(s,year):
    key=f"{year}/{s.station}.csv"
    r=dict(station=s.station,year=year,status="blocked")
    try:
        d,meta=process((key,"Japan"),year=year)
        r.update(downloaded=True,raw_rows=meta["raw_rows"])
        if d.STATION.nunique()!=1 or str(d.STATION.iloc[0])!=s.station:
            return dict(r,reason="station_identity_mismatch")
        for col,val,tol in (("LATITUDE",s.lat,.02),("LONGITUDE",s.lon,.02),("ELEVATION",s.elevation,50)):
            a=d[col].dropna()
            if not len(a) or np.max(np.abs(a-val))>tol:return dict(r,reason="station_geometry_changed")
        q=d.set_index("slot").sort_index()
        if q.index.has_duplicates:raise ValueError("duplicate station slot")
        schedule=pd.date_range(f"{year}-01-01",f"{year+1}-01-01",freq="6h",inclusive="left",tz="UTC")
        a=rate(q.fog.astype(float),schedule)
        b=rate(q.fog.astype(float).where(q.fog.eq(1)|q.weather_code_available),schedule)
        r.update({k:v for k,v in a.items()})
        r.update(explicit_rate=b["rate"],explicit_coverage=b["coverage"])
        r["status"]="supported" if a["rate"] is not None else "blocked"
        r["reason"]="" if r["status"]=="supported" else "calendar_support"
        return r
    except Exception as e:return dict(r,downloaded=r.get("downloaded",False),reason="source_or_parse",error=repr(e))

def run(stations,year,out):
    if year not in YEARS:raise ValueError("not frozen year")
    out=pathlib.Path(out);out.mkdir(parents=True,exist_ok=True)
    d=cohort(stations)
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
        rows=list(ex.map(lambda s:station_year(s,year),d.itertuples(index=False)))
    q=pd.DataFrame(rows)
    q.to_csv(out/"station_year_rates.csv",index=False)
    r=dict(year=year,planned=len(q),downloaded=int(q.downloaded.eq(True).sum()),
        supported=int(q.status.eq("supported").sum()),
        explicit_supported=int(q.get("explicit_rate",pd.Series(dtype=float)).notna().sum()),
        blocked=q.loc[q.status.ne("supported"),"reason"].value_counts().to_dict())
    (out/"summary.json").write_text(json.dumps(r,indent=2))
    print("YEAR_SUMMARY "+json.dumps(r),flush=True)

def corr(a,b):
    ok=np.isfinite(a)&np.isfinite(b)
    a,b=np.asarray(a)[ok],np.asarray(b)[ok]
    return dict(n=len(a),rho=float(spearmanr(a,b).statistic) if len(a)>=20 and np.std(a)>0 and np.std(b)>0 else None)

def merge(stations,root,out):
    out=pathlib.Path(out);out.mkdir(parents=True,exist_ok=True)
    d=cohort(stations)
    paths=sorted(pathlib.Path(root).rglob("station_year_rates.csv"))
    if len(paths)!=len(YEARS):raise ValueError("four pinned year outputs required")
    q=pd.concat([pd.read_csv(p,dtype={"station":str}) for p in paths],ignore_index=True)
    if q.duplicated(["station","year"]).any() or set(q.year)!=set(YEARS) or len(q)!=len(d)*len(YEARS):
        raise ValueError("incomplete station-year ledger")
    if any(set(g.station)!=set(d.station) for _,g in q.groupby("year")):raise ValueError("wrong site cohort")
    for k in ("rate","lower","upper","explicit_rate"):
        if k not in q:q[k]=np.nan
    wide=q.pivot(index="station",columns="year",values="rate").reindex(columns=YEARS)
    wide.columns=[str(v) for v in wide.columns]
    wide["years_supported"]=wide.notna().sum(axis=1)
    wide["fog_multiyear"]=wide[[str(y) for y in YEARS]].mean(axis=1).where(wide.years_supported.ge(3))
    wide["fog_4years"]=wide["fog_multiyear"].where(wide.years_supported.eq(4))
    wide["fog_year_sd"]=wide[[str(y) for y in YEARS]].std(axis=1).where(wide.years_supported.ge(3))
    wide=wide.reset_index().merge(d[["station","annual_rate","lat","lon","elevation"]],on="station",validate="one_to_one")
    r=dict(status="historical_label_rate_temporal_stability",planned_station_years=len(q),
        supported_station_years=int(q.status.eq("supported").sum()),sites_3of4=int(wide.fog_multiyear.notna().sum()),
        sites_4of4=int(wide.fog_4years.notna().sum()),explicit_supported_station_years=int(q.explicit_rate.notna().sum()),
        correlation_2024_vs_multiyear=corr(wide.annual_rate,wide.fog_multiyear),
        correlation_2024_vs_all4=corr(wide.annual_rate,wide.fog_4years),
        per_year={str(y):corr(wide.annual_rate,wide[str(y)]) for y in YEARS},
        warning="2024-selected station cohort; historical visibility label rate, four fixed UTC times/day, not all-hour or mountain fog. Reporting changes may persist. No refit or ecological data used.")
    wide.to_csv(out/"multiyear_rates.csv",index=False)
    q.to_csv(out/"station_year_ledger.csv",index=False)
    (out/"summary.json").write_text(json.dumps(r,indent=2,allow_nan=False))
    print("MULTIYEAR_SUMMARY "+json.dumps(r,allow_nan=False),flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--stations",required=True);p.add_argument("--year",type=int);p.add_argument("--merge");p.add_argument("--out",required=True)
    a=p.parse_args()
    if a.merge:merge(a.stations,a.merge,a.out)
    elif a.year:run(a.stations,a.year,a.out)
    else:p.error("year or merge required")
