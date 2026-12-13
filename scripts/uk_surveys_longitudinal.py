"""2015–24 observed-fog longitudinal survey support and held-out changes.
No unobserved index or species becomes zero; no private survey coordinates exported.
"""
import argparse,concurrent.futures,hashlib,json,pathlib,tempfile
import numpy as np
import pandas as pd
from pyproj import Transformer
from kiri.fog_longitudinal import YEARS,TRANSITIONS,consecutive,station_changes,support,screen
from kiri.fog_grid_climate import grid_center
from kiri.fog_monitoring import station_join
from kiri.npms_cover_temporal import clean_occurrences
from kiri.npms_longitudinal import annual_visits,visit_pairs,cover_differences
from scripts.uk_expanded_station_support import survey_geometry
from scripts.uk_monitoring_fog import acquire_tables,ids
from scripts.npms_monad_support import geometry,monad_corner
from scripts.japan_inverse_environment import acquire_dem,sample
from scripts.inverse_sdm_real_pilot import session
from scripts.global_fog_region_weather import one
from scripts.uk_surveys_grid_climate import URL,CLIMATE_ATTRIBUTION,ANNUAL_COLUMNS,fetch_grid

MAX_STATIONS=115
MAX_GRID_REQUESTS=230

def older_grid(k):
    """Same native ERA5 source and exact six-year calendar, no source fallback."""
    lat,lon=k
    meta=dict(grid_lat=lat,grid_lon=lon,status="blocked",interval="2015-2020")
    try:
        s=session()
        params=dict(latitude=lat,longitude=lon,start_date="2015-01-01",end_date="2020-12-31",
            models="era5",daily="temperature_2m_mean,precipitation_sum",timezone="GMT",
            elevation="nan",cell_selection="nearest",temperature_unit="celsius",precipitation_unit="mm")
        with s.get(URL,params=params,timeout=(20,100)) as r:
            meta["http_status"]=r.status_code;r.raise_for_status()
            if len(r.content)>2_000_000:raise ValueError("response cap")
            meta["response_sha256"]=hashlib.sha256(r.content).hexdigest();d=r.json()
        if d.get("error") or abs(float(d["latitude"])-lat)>1e-4 or abs(float(d["longitude"])-lon)>1e-4:
            raise ValueError("grid identity")
        if d.get("utc_offset_seconds")!=0 or d["daily_units"].get("temperature_2m_mean")!="°C" or d["daily_units"].get("precipitation_sum")!="mm":
            raise ValueError("calendar/units")
        z=d["daily"];cal=pd.date_range("2015-01-01","2020-12-31")
        if not pd.DatetimeIndex(pd.to_datetime(z["time"])).equals(cal):raise ValueError("calendar")
        t=np.asarray(z["temperature_2m_mean"],float);p=np.asarray(z["precipitation_sum"],float)
        if len(t)!=len(cal) or len(p)!=len(cal) or not np.isfinite(t).all() or not np.isfinite(p).all() or (p<0).any() or (t<-90).any() or (t>65).any():raise ValueError("daily values")
        a=pd.DataFrame(dict(date=cal,t=t,p=p))
        a=a[~(a.date.dt.month.eq(2)&a.date.dt.day.eq(29))].copy()
        rows=[]
        for year,g in a.groupby(a.date.dt.year):
            if len(g)!=365:raise ValueError("common day count")
            rows.append(dict(grid_lat=lat,grid_lon=lon,year=int(year),days=365,temperature_C=float(g.t.mean()),
                precipitation_daily_mm=float(g.p.mean()),precipitation_365day_mm=float(g.p.sum())))
        if len(rows)!=6:raise ValueError("annual count")
        meta.update(status="supported",reason="");return meta,rows
    except Exception as e:
        meta["reason"]=repr(e)[:500];return meta,[]

def fetch_interval(task):
    interval,k=task
    if interval=="2015-2020":return older_grid(k)
    m,z=fetch_grid(k);m["interval"]="2021-2024";return m,z

def npms_geometry(t):
    s=t["sampleinfowithlatlong_2015to2025.csv"];l=t["locations_2015to2025.csv"]
    s=s.copy()
    if len(s)!=27611 or s.id.isna().any() or s.id.duplicated().any():raise ValueError("NPMS sample keys")
    s["year"]=pd.to_datetime(s.date_start,errors="coerce",dayfirst=True,format="mixed").dt.year
    q=s[s.year.isin(YEARS)&s.monadCRS.str.upper().eq("OSGB")&s.country.eq("Britain")].copy()
    a=np.array([monad_corner(x) for x in q.monad],float).reshape(-1,2)
    q["east"]=a[:,0];q["north"]=a[:,1];q=q[np.isfinite(q[["east","north"]]).all(axis=1)].copy()
    lon=pd.to_numeric(q.LONGITUDE,errors="coerce");lat=pd.to_numeric(q.LATITUDE,errors="coerce")
    x,y=Transformer.from_crs(4326,27700,always_xy=True).transform(lon.to_numpy(),lat.to_numpy())
    q=q[(x>=q.east-10)&(x<=q.east+1010)&(y>=q.north-10)&(y<=q.north+1010)&q.location_id.isin(l.location_id)].copy()
    if int(q.year.between(2021,2024).sum())!=7873:raise ValueError("V0.17 recent geometry")
    return q

def phase_fog(stations,hist):
    a=hist.loc[hist.status.eq("supported"),["station","year","rate"]].rename(columns={"rate":"fog"})
    b=stations.melt(id_vars=["station"],value_vars=["2021","2022","2023","2024"],var_name="year",value_name="fog")
    b["year"]=b.year.astype(int)
    f=pd.concat([a,b],ignore_index=True)
    if f.duplicated(["station","year"]).any():raise ValueError("fog year keys")
    f=f[np.isfinite(f.fog)&f.fog.between(0,1)].copy()
    prev=f.rename(columns={"fog":"prior"});prev["year"]+=1
    d=f.merge(prev,on=["station","year"],validate="one_to_one")
    d=d[d.year.isin(TRANSITIONS)].copy();d["df"]=d.fog-d.prior
    return d[["station","year","df"]].merge(stations[["station","block","grid_lat","grid_lon"]],on="station",validate="many_to_one")

def support_only(panels,fog):
    out=[];use=set();data=[]
    for meta,d in panels:
        g=station_changes(d,meta["min_sites_per_station"])
        j=g.merge(fog,on=["station","year"],validate="many_to_one")
        counts={};eligible=[]
        for sp,x in j.groupby("sp"):
            _,_,_,ok=support(x)
            if ok:eligible.append(sp);use.update(x.station)
        r=dict(**meta,site_species_transitions=len(d),stations_before_weather=int(d.station.nunique()),
            species_before_weather=int(d.sp.nunique()),station_species_year_rows=len(j),
            stations_with_fog=int(j.station.nunique()),species_with_fog=int(j.sp.nunique()),
            preclimate_eligible_species=len(eligible),
            station_years_by_year={str(k):int(v) for k,v in j[["station","year"]].drop_duplicates().groupby("year").size().items()})
        out.append(r);data.append((meta,j,eligible))
        print("LONG_SUPPORT "+json.dumps(r,allow_nan=False),flush=True)
    return out,use,data

def covariate_changes(annual):
    q=annual.copy()
    if q.duplicated(["grid_lat","grid_lon","year"]).any():raise ValueError("climate keys")
    q=q[np.isfinite(q.temperature_C)&np.isfinite(q.precipitation_daily_mm)&q.precipitation_daily_mm.ge(0)&q.days.eq(365)].copy()
    q["r"]=np.log1p(q.precipitation_daily_mm)
    q=q[["grid_lat","grid_lon","year","temperature_C","r"]]
    prev=q.rename(columns={"temperature_C":"t0","r":"r0"});prev["year"]+=1
    d=q.merge(prev,on=["grid_lat","grid_lon","year"],validate="one_to_one")
    d["dt"]=d.temperature_C-d.t0;d["dr"]=d.r-d.r0
    return d[["grid_lat","grid_lon","year","dt","dr"]]

def run(stationpath,cachepath,out):
    out=pathlib.Path(out);out.mkdir(parents=True,exist_ok=True)
    w=pd.read_csv(stationpath,dtype={"station":str})
    if len(w)!=237 or w.station.duplicated().any():raise ValueError("V0.19 station roster")
    w["complete_weather"]=w[["2021","2022","2023","2024"]].notna().all(axis=1)
    if int(w.complete_weather.sum())!=115:raise ValueError("V0.19 weather support")
    w["block"]=[f"{int(np.floor(x/2))}:{int(np.floor(y/2))}" for x,y in zip(w.lon,w.lat)]
    w[["grid_lat","grid_lon"]]=pd.DataFrame([grid_center(a,b) for a,b in zip(w.lat,w.lon)],index=w.index)
    panels=[];visit_support=[];names={}
    with tempfile.TemporaryDirectory() as tmp:
        root=pathlib.Path(tmp);_,b=survey_geometry(root)
        h=acquire_dem(session(),root)
        if h!="c52cdf0e838909876ef0082c6b955a985e70accf13315f813519d0a68f380cca":raise ValueError("DEM hash")
        b["elevation"]=sample(root/"wc2.1_5m_elev.tif",b)
        b.loc[~b.elevation.between(-100,5000),"elevation"]=np.nan
        t,um=acquire_tables("ukbms_indices",root)
        x=t["ukbmssiteindices2024.csv"].rename(columns={"SITE_CODE":"site","SPECIES_CODE":"sp","YEAR":"year","SITE_INDEX":"value","SPECIES":"name"})
        x["site"]=ids(x.site);x["year"]=pd.to_numeric(x.year,errors="coerce");x["value"]=pd.to_numeric(x.value,errors="coerce")
        x=x[x.year.isin(YEARS)&x.site.notna()&x.sp.notna()].copy()
        x=x[~x.duplicated(["site","sp","year"],keep=False)]
        x=x[np.isfinite(x.value)&x.value.ge(0)].copy();x["year"]=x.year.astype(int)
        names["UKBMS"]=x.groupby("sp").name.agg(lambda a:sorted(set(a.dropna()))[0] if a.notna().any() else None).to_dict()
        count=x.groupby(["site","year"]).sp.nunique().rename("n").reset_index()
        count=count[count.n.ge(10)]
        prev=count[["site","year"]].copy();prev["year"]+=1
        multi=count[["site","year"]].merge(prev,on=["site","year"],validate="one_to_one")
        static_ok=set(b.loc[pd.to_numeric(b.Length,errors="coerce").gt(0)&pd.to_numeric(b.N_sections,errors="coerce").gt(0),"site"])
        t,nm=acquire_tables("npms",root)
        q=npms_geometry(t);occ=clean_occurrences(t["occurrences_2015to2025.csv"])
        attr=t["sampleattributes_2015to2025.csv"];dom=t["dominscores.csv"]
        names["NPMS"]=occ.groupby("taxonversionkey").preferred_taxon.agg(lambda a:sorted(set(a.dropna()))[0] if a.notna().any() else None).to_dict()
        requested=set()
        for radius,ns,nst,npvis in [(5,121,41,180),(10,456,71,398)]:
            s=station_join(b,w,radius*1000);s=s[s.reason.eq("")].copy()
            if (len(s),s.station.nunique())!=(ns,nst):raise ValueError("V0.19 UKBMS geometry replay")
            d=consecutive(x.merge(s[["site","station"]],on="site",validate="many_to_one"),["site","station","sp"])
            requested.update(s.station)
            for scope in ("multispecies_transect_like","all_ukbms"):
                v=d[d.site.isin(static_ok)].merge(multi,on=["site","year"],validate="many_to_one") if scope.startswith("multi") else d
                for minimum in (1,2):
                    panels.append((dict(source="UKBMS",radius_km=radius,scope=scope,season="annual",min_sites_per_station=minimum),v))
            g=geometry(q,w,root,radius*1000)
            g=g[g.reason.eq("")&g.survey_id.eq("154")].copy()
            if int(g.year.between(2021,2024).sum())!=npvis:raise ValueError("V0.19 NPMS geometry replay")
            requested.update(g.station)
            v=annual_visits(g,attr);p=visit_pairs(v)
            for season in ("spring","late_summer"):
                pp=p[p.season.eq(season)].copy()
                meta=dict(radius_km=radius,season=season,selected_visit_pairs=len(pp),
                    repeat_locations=int(pp.site.nunique()),repeat_stations=int(pp.station.nunique()),
                    same_account_pairs=int(pp.same_account.sum()),
                    pairs_by_year={str(k):int(v) for k,v in pp.year.value_counts().sort_index().items()})
                visit_support.append(meta);print("LONG_NPMS_VISITS "+json.dumps(meta,allow_nan=False),flush=True)
                for scope in ("verified_only","verified_or_plausible"):
                    dd,_=cover_differences(pp,occ,dom,scope=="verified_only")
                    for minimum in (1,2):
                        panels.append((dict(source="NPMS",radius_km=radius,scope=scope,season=season,min_sites_per_station=minimum),dd))
        req=w[w.station.isin(requested)].copy()
        if len(req)>MAX_STATIONS or not req.complete_weather.all():raise ValueError("historical station cap/support")
        plan=dict(stations=len(req),additional_station_years=len(req)*6,interval="2015-2020",old_observed_rates="V0.19 2021-2024")
        print("LONG_WEATHER_PLAN "+json.dumps(plan),flush=True)
        jobs=[(s,y) for s in req.itertuples(index=False) for y in range(2015,2021)]
        with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
            rows=list(ex.map(lambda k:one(*k),jobs))
    hist=pd.DataFrame(rows)
    if len(hist)!=len(jobs) or hist.duplicated(["station","year"]).any():raise ValueError("history ledger")
    hist.to_csv(out/"historical_station_year_ledger.csv",index=False)
    fog=phase_fog(req,hist)
    sup,use,pdata=support_only(panels,fog)
    report=dict(status="longitudinal_support_only",source_runs=[49048072597,49059490284],
        plan=plan,historical_downloads=int(hist.downloaded.sum()),historical_supported_years=int(hist.status.eq("supported").sum()),
        supported_fog_station_year_transitions=len(fog),npms_visit_support=visit_support,preclimate_support=sup,
        climate_attribution=CLIMATE_ATTRIBUTION,survey_attribution=[um["attribution"],nm["attribution"]],panels=[])
    print("LONG_PRECLIMATE "+json.dumps(dict(stations_with_eligible_taxa=len(use),
        historical_supported_years=report["historical_supported_years"],fog_transitions=len(fog)),allow_nan=False),flush=True)
    if use:
        # Reuse all V0.21 successfully acquired annual values, including
        # cells not ultimately used. Only request missing interval keys.
        cache=pd.read_csv(cachepath)
        if len(cache)!=112 or cache.duplicated(["grid_lat","grid_lon","year"]).any() or not cache.days.eq(365).all():
            raise ValueError("V0.21 climate cache")
        if not np.isfinite(cache[["temperature_C","precipitation_daily_mm","grid_lat","grid_lon"]]).all(axis=None) or not cache.precipitation_daily_mm.ge(0).all():raise ValueError("cache values")
        cells=sorted(set(zip(req.loc[req.station.isin(use),"grid_lat"],req.loc[req.station.isin(use),"grid_lon"])))
        cached=set(zip(cache.grid_lat,cache.grid_lon))
        tasks=[("2015-2020",k) for k in cells]+[("2021-2024",k) for k in cells if k not in cached]
        report["climate_plan"]=dict(native_cells=len(cells),new_requests=len(tasks),reused_recent_cells=len(set(cells)&cached))
        print("LONG_CLIMATE_PLAN "+json.dumps(report["climate_plan"]),flush=True)
        if len(tasks)>MAX_GRID_REQUESTS:
            report["status"]="blocked_climate_request_cap"
        else:
            with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
                got=list(ex.map(fetch_interval,tasks))
            ledger=pd.DataFrame([m for m,_ in got]);ledger.to_csv(out/"grid_climate_ledger.csv",index=False)
            new=pd.DataFrame([v for _,rr in got for v in rr],columns=ANNUAL_COLUMNS)
            annual=pd.concat([cache,new],ignore_index=True)
            annual.to_csv(out/"grid_annual_climate.csv",index=False)
            c=covariate_changes(annual)
            allrows=[]
            for meta,j,eligible in pdata:
                k=j[j.sp.isin(eligible)].merge(c,on=["grid_lat","grid_lon","year"],validate="many_to_one")
                vals=[]
                for sp in eligible:
                    a=k[k.sp.eq(sp)]
                    if a.empty:r=dict(sp=str(sp),status="blocked",reason="no_climate_support")
                    else:r=screen(a)
                    r["species_name"]=names[meta["source"]].get(sp);vals.append(dict(**meta,**r))
                d=pd.DataFrame(vals,columns=None if vals else ["sp","status","reason"])
                allrows.append(d)
                ss=dict(**meta,preclimate_eligible_species=len(eligible),species_with_climate=int(k.sp.nunique()),
                    tested=int(d.status.eq("tested").sum()),
                    signals=int(d.get("longitudinal_relative_signal",pd.Series(dtype=bool)).eq(True).sum()),
                    blocked=d.loc[d.status.eq("blocked"),"reason"].value_counts().to_dict())
                report["panels"].append(ss);print("LONG_PANEL "+json.dumps(ss,allow_nan=False),flush=True)
            pd.concat(allrows,ignore_index=True).to_csv(out/"species_longitudinal_contrasts.csv",index=False)
            report.update(status="longitudinal_observed_fog_temporal_pattern",climate_supported_requests=int(ledger.status.eq("supported").sum()))
    report["warning"]="New unbalanced consecutive-year estimand, not relaxation or rerun of V0.20/21. Earlier years 2015-20, later 2021-24; 2020->2021 bridge omitted. Observed annual visibility label rate at nearby station, not plot microclimate. ERA5 covariates include total precipitation; reanalysis error and assimilation remain. UKBMS valid observed indices, NPMS only observed matched cover at both visits; no non-detections inferred. Adjacent changes share endpoints within phases, no independent-year replicates or p-values. Centered held-out spatial pattern, not absolute forecasting or causal response. Same geography, observer/management effects remain. No raw survey coordinates or identifiers exported."
    (out/"summary.json").write_text(json.dumps(report,indent=2,allow_nan=False))
    print("LONG_SUMMARY "+json.dumps(report,allow_nan=False),flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("stations","climate-cache","out"):p.add_argument("--"+k,required=True)
    a=p.parse_args();run(a.stations,a.climate_cache,a.out)
