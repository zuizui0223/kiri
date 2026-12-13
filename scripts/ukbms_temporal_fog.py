"""V0.20 annual standardized survey index changes with observed weather controls."""
import argparse,concurrent.futures,io,json,pathlib,tempfile
import numpy as np
import pandas as pd
from kiri.fog_monitoring_temporal import common_daily_weather,change_table,screen,YEARS
from kiri.fog_monitoring import complete_indices,station_join
from scripts.uk_expanded_station_support import survey_geometry
from scripts.uk_monitoring_fog import acquire_tables,ids
from scripts.japan_inverse_environment import acquire_dem,sample
from scripts.inverse_sdm_real_pilot import session
from scripts.global_visibility import session as noaa_session,get
BASE="https://noaa-gsod-pds.s3.amazonaws.com"

def fetch_station(s):
    r=dict(station=s.station,status="blocked")
    tables={}
    try:
        for year in YEARS:
            url=f"{BASE}/{year}/{s.station}.csv"
            d=pd.read_csv(io.BytesIO(get(noaa_session(),url).content),dtype=str)
            if not {"STATION","DATE","LATITUDE","LONGITUDE","ELEVATION","TEMP","TEMP_ATTRIBUTES","PRCP","PRCP_ATTRIBUTES"}<=set(d):raise ValueError("GSOD schema")
            if d.STATION.nunique()!=1 or d.STATION.iloc[0]!=s.station:raise ValueError("station identity")
            for c,v,tol in [("LATITUDE",s.lat,.02),("LONGITUDE",s.lon,.02),("ELEVATION",s.elevation,50)]:
                a=pd.to_numeric(d[c],errors="coerce")
                if not len(a) or a.isna().any() or (a-v).abs().max()>tol:raise ValueError("station geometry")
            tables[year]=d
        info,v=common_daily_weather(tables);r.update(info)
        if v is None:return dict(r,reason="calendar_rain_temperature_support"),None
        out=dict(station=s.station,block=f"{int(np.floor(s.lon/2))}:{int(np.floor(s.lat/2))}")
        for name,a,b in [("early",2021,2022),("late",2023,2024)]:
            out["dt_"+name]=v[b]["temperature"]-v[a]["temperature"]
            out["dr_"+name]=np.log1p(v[b]["rain_daily"])-np.log1p(v[a]["rain_daily"])
            out["df_"+name]=getattr(s,"y"+str(b))-getattr(s,"y"+str(a))
        return dict(r,status="supported",reason=""),out
    except Exception as e:return dict(r,reason=repr(e),downloaded_years=len(tables)),None

def run(stationpath,out):
    out=pathlib.Path(out);out.mkdir(parents=True,exist_ok=True)
    w=pd.read_csv(stationpath,dtype={"station":str})
    if len(w)!=237 or w.station.duplicated().any():raise ValueError("expanded station roster")
    w["complete_weather"]=w[[str(y) for y in YEARS]].notna().all(axis=1)
    if int(w.complete_weather.sum())!=115:raise ValueError("V0.19 weather support")
    with tempfile.TemporaryDirectory() as tmp:
        root=pathlib.Path(tmp);_,b=survey_geometry(root)
        h=acquire_dem(session(),root)
        if h!="c52cdf0e838909876ef0082c6b955a985e70accf13315f813519d0a68f380cca":raise ValueError("DEM digest")
        b["elevation"]=sample(root/"wc2.1_5m_elev.tif",b)
        b.loc[~b.elevation.between(-100,5000),"elevation"]=np.nan
        t,_=acquire_tables("ukbms_indices",root)
        x=t["ukbmssiteindices2024.csv"].rename(columns={"SITE_CODE":"site","SPECIES_CODE":"sp","YEAR":"year","SITE_INDEX":"value","SPECIES":"name"})
        x["site"]=ids(x.site);x["year"]=pd.to_numeric(x.year,errors="coerce");x["value"]=pd.to_numeric(x.value,errors="coerce")
        wide=complete_indices(x)
        if len(wide)!=11853:raise ValueError("V0.16 complete index denominator")
        names=x.groupby("sp").name.agg(lambda v:sorted(set(v.dropna()))[0]).to_dict()
        recent=x[x.year.isin(YEARS)&x.value.ge(0)&np.isfinite(x.value)]
        multi=recent.groupby(["site","year"]).sp.nunique().unstack().reindex(columns=YEARS).fillna(0).ge(10).all(axis=1)
        b["multi"]=b.site.map(multi).eq(True)&pd.to_numeric(b.Length,errors="coerce").gt(0)&pd.to_numeric(b.N_sections,errors="coerce").gt(0)
        sites={}
        for radius,nsite,nstation in [(5,38,18),(10,115,39)]:
            q=station_join(b,w,radius*1000)
            q=q[q.reason.eq("")&q.site.isin(wide.site)].copy()
            if len(q)!=nsite or q.station.nunique()!=nstation:raise ValueError("V0.19 site replay")
            sites[radius]=q
        requested=w[w.station.isin(sites[10].station)].rename(columns={str(y):"y"+str(y) for y in YEARS})
        print("TEMPORAL_PLAN "+json.dumps(dict(stations=len(requested),station_years=4*len(requested))),flush=True)
        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
            rows=list(ex.map(fetch_station,requested.itertuples(index=False)))
    ledger=pd.DataFrame([r for r,_ in rows]);ledger.to_csv(out/"gsod_station_ledger.csv",index=False)
    weather=pd.DataFrame([v for _,v in rows if v is not None],columns=["station","block","dt_early","dr_early","df_early","dt_late","dr_late","df_late"])
    report=dict(status="within_site_annual_index_temporal_pattern",weather_requested=len(requested),weather_supported=len(weather),
        weather_blocked=ledger.loc[ledger.status.ne("supported"),"reason"].value_counts().to_dict(),panels=[])
    all_rows=[]
    for radius,q in sites.items():
        for scope in ("multispecies_transect_like","all_ukbms"):
            a=q[q.multi] if scope.startswith("multi") else q
            for m in (1,2):
                g=change_table(wide,a,weather,m);rows=[]
                for _,v in g.groupby("sp",sort=True):rows.append(screen(v))
                d=pd.DataFrame(rows,columns=None if rows else ["sp","status","reason"])
                d["species_name"]=d.sp.map(names);d["radius_km"]=radius;d["scope"]=scope;d["min_sites_per_station"]=m
                all_rows.append(d)
                r=dict(radius_km=radius,scope=scope,min_sites_per_station=m,
                    sites_before_weather=len(a),sites_with_weather=int(a.station.isin(weather.station).sum()),
                    stations_with_weather=int(a.loc[a.station.isin(weather.station),"station"].nunique()),
                    species=len(d),tested=int(d.status.eq("tested").sum()),
                    signals=int(d.get("temporal_fog_index_signal",pd.Series(dtype=bool)).eq(True).sum()),
                    blocked=d.loc[d.status.eq("blocked"),"reason"].value_counts().to_dict())
                report["panels"].append(r);print("TEMPORAL_PANEL "+json.dumps(r,allow_nan=False),flush=True)
    pd.concat(all_rows,ignore_index=True).to_csv(out/"species_temporal_contrasts.csv",index=False)
    report["warning"]="Annual index changes at identical monitored sites, not occupancy or actual abundance. GSOD temperature and precipitation are common-calendar-day means, not complete annual rainfall totals; D/F/G only, no missing-as-zero. Fog annual historical visibility-label rate, not organism exposure. Centered late-period pattern is not absolute forecasting, same geography not independent sites. Targeted surveys may remain; no causal or multiplicity confirmation."
    (out/"summary.json").write_text(json.dumps(report,indent=2,allow_nan=False))
    print("TEMPORAL_SUMMARY "+json.dumps(report,allow_nan=False),flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--stations",required=True);p.add_argument("--out",required=True);a=p.parse_args();run(a.stations,a.out)
