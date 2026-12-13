"""V0.21: observed fog + ERA5 covariates for UK survey annual changes.

Only public weather coordinates and aggregate taxon results leave the runner.
No plot identifiers, raw species-by-location matrices or observer IDs exported.
"""
import argparse,concurrent.futures,hashlib,json,pathlib,tempfile
import numpy as np
import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry
from kiri.fog_grid_climate import grid_center,daily_summary,station_changes,YEARS
from kiri.fog_monitoring_temporal import change_table,screen
from kiri.fog_monitoring import complete_indices,station_join
from kiri.npms_cover_temporal import visits,clean_occurrences,cover_wide
from scripts.uk_expanded_station_support import survey_geometry
from scripts.npms_monad_support import geometry
from scripts.uk_monitoring_fog import acquire_tables,ids
from scripts.japan_inverse_environment import acquire_dem,sample
from scripts.inverse_sdm_real_pilot import session as dem_session

URL="https://archive-api.open-meteo.com/v1/archive"
MAX_GRID=60
ANNUAL_COLUMNS=["grid_lat","grid_lon","year","days","temperature_C","precipitation_daily_mm","precipitation_365day_mm"]
CLIMATE_ATTRIBUTION="ERA5 (ECMWF/Copernicus Climate Change Service), historical daily weather provided by Open-Meteo; https://open-meteo.com/en/docs/historical-weather-api . No elevation downscaling."

def fetch_grid(k):
    lat,lon=k
    meta=dict(grid_lat=lat,grid_lon=lon,status="blocked")
    try:
        s=requests.Session()
        s.headers["User-Agent"]="kiri-noncommercial-academic-research/0.21"
        s.mount("https://",HTTPAdapter(max_retries=Retry(total=1,backoff_factor=2,
            status_forcelist=[500,502,503,504],allowed_methods=["GET"])))
        params=dict(latitude=lat,longitude=lon,start_date="2021-01-01",end_date="2024-12-31",
            models="era5",daily="temperature_2m_mean,precipitation_sum",
            timezone="GMT",elevation="nan",cell_selection="nearest",
            temperature_unit="celsius",precipitation_unit="mm")
        with s.get(URL,params=params,timeout=(15,100)) as r:
            meta["http_status"]=r.status_code
            r.raise_for_status()
            raw=r.content
            if len(raw)>2_000_000:raise ValueError("response size cap")
            meta["response_sha256"]=hashlib.sha256(raw).hexdigest()
            d=r.json()
        rows=daily_summary(d,lat,lon)
        for row in rows:row.update(grid_lat=lat,grid_lon=lon)
        meta.update(status="supported",reason="",years=len(rows))
        return meta,rows
    except Exception as e:
        # Do not silently replace the dataset or reduce calendar support.
        meta["reason"]=repr(e)[:500]
        return meta,[]

def screen_panel(wide,sites,weather,min_sites,names,meta):
    g=change_table(wide,sites,weather,min_sites)
    rows=[screen(v) for _,v in g.groupby("sp",sort=True)]
    d=pd.DataFrame(rows,columns=None if rows else ["sp","status","reason"])
    d["species_name"]=d.sp.map(names)
    for k,v in meta.items():d[k]=v
    d["min_sites_per_station"]=min_sites
    s=dict(**meta,min_sites_per_station=min_sites,
        sites_before_weather=int(sites.site.nunique()),
        sites_with_weather=int(sites.loc[sites.station.isin(weather.station),"site"].nunique()),
        stations_with_weather=int(sites.loc[sites.station.isin(weather.station),"station"].nunique()),
        species_with_4year_values=int(wide.sp.nunique()),
        site_species_rows=len(wide),species_with_station_change=len(d),
        tested=int(d.status.eq("tested").sum()),
        signals=int(d.get("temporal_fog_index_signal",pd.Series(dtype=bool)).eq(True).sum()),
        blocked=d.loc[d.status.eq("blocked"),"reason"].value_counts().to_dict())
    return d,s

def run(stationpath,out):
    out=pathlib.Path(out);out.mkdir(parents=True,exist_ok=True)
    w=pd.read_csv(stationpath,dtype={"station":str})
    if len(w)!=237 or w.station.duplicated().any():raise ValueError("expanded station roster")
    w["complete_weather"]=w[[str(y) for y in YEARS]].notna().all(axis=1)
    if int(w.complete_weather.sum())!=115:raise ValueError("V0.19 weather support")
    with tempfile.TemporaryDirectory() as tmp:
        root=pathlib.Path(tmp);q,b=survey_geometry(root)
        digest=acquire_dem(dem_session(),root)
        if digest!="c52cdf0e838909876ef0082c6b955a985e70accf13315f813519d0a68f380cca":raise ValueError("DEM digest")
        b["elevation"]=sample(root/"wc2.1_5m_elev.tif",b)
        b.loc[~b.elevation.between(-100,5000),"elevation"]=np.nan
        t,ukmanifest=acquire_tables("ukbms_indices",root)
        x=t["ukbmssiteindices2024.csv"].rename(columns={"SITE_CODE":"site","SPECIES_CODE":"sp","YEAR":"year","SITE_INDEX":"value","SPECIES":"name"})
        x["site"]=ids(x.site);x["year"]=pd.to_numeric(x.year,errors="coerce");x["value"]=pd.to_numeric(x.value,errors="coerce")
        wide=complete_indices(x)
        if len(wide)!=11853:raise ValueError("V0.16 complete index denominator")
        names=x.groupby("sp").name.agg(lambda v:sorted(set(v.dropna()))[0]).to_dict()
        recent=x[x.year.isin(YEARS)&x.value.ge(0)&np.isfinite(x.value)]
        multi=recent.groupby(["site","year"]).sp.nunique().unstack().reindex(columns=YEARS).fillna(0).ge(10).all(axis=1)
        b["multi"]=b.site.map(multi).eq(True)&pd.to_numeric(b.Length,errors="coerce").gt(0)&pd.to_numeric(b.N_sections,errors="coerce").gt(0)
        uk={}
        for radius,nsite,nstation in [(5,38,18),(10,115,39)]:
            z=station_join(b,w,radius*1000)
            z=z[z.reason.eq("")&z.site.isin(wide.site)].copy()
            if len(z)!=nsite or z.station.nunique()!=nstation:raise ValueError("V0.19 UKBMS site replay")
            uk[radius]=z
        # V0.19 survey geometry also pins the NPMS official Inventory code.
        # Read the archive again using the same pinned member digests.
        t,npmanifest=acquire_tables("npms",root)
        occ=clean_occurrences(t["occurrences_2015to2025.csv"])
        attr=t["sampleattributes_2015to2025.csv"];dom=t["dominscores.csv"]
        npnames=occ.groupby("taxonversionkey").preferred_taxon.agg(lambda z:sorted(set(z.dropna()))[0] if z.notna().any() else None).to_dict()
        npvis={};npsupport=[]
        for radius,ns,nl,nst in [(5,180,46,11),(10,398,105,18)]:
            z=geometry(q,w,root,radius*1000)
            z=z[z.reason.eq("")&z.survey_id.eq("154")].copy()
            if (len(z),z.location_id.nunique(),z.station.nunique())!=(ns,nl,nst):raise ValueError("V0.19 Inventory replay")
            v=visits(z,attr)
            npvis[radius]=v
            for season in ("spring","late_summer"):
                g=v[v.season.eq(season)]
                item=dict(radius_km=radius,season=season,inventory_samples_before_repeat=ns,
                    repeat_samples=len(g),repeat_locations=int(g.site.nunique()),repeat_stations=int(g.station.nunique()),
                    same_recorder_locations=int(g.loc[g.same_recorder_account,"site"].nunique()))
                npsupport.append(item);print("NPMS_REPEAT_SUPPORT "+json.dumps(item,allow_nan=False),flush=True)
        # Weather request set determined by fixed geometry and four-year visit
        # eligibility only; no species effect or fog-change selection.
        stations=set(uk[10].station)
        for v in npvis.values():stations.update(v.station)
        req=w[w.station.isin(stations)].copy()
        if not req.complete_weather.all():raise ValueError("incomplete observed fog years")
        grid=sorted(set(grid_center(a,b) for a,b in zip(req.lat,req.lon)))
        plan=dict(stations=len(req),ukbms_stations=int(uk[10].station.nunique()),
            npms_repeat_stations=int(len(set().union(*(set(v.station) for v in npvis.values())))),
            native_grid_cells=len(grid),source="ERA5 via Open-Meteo")
        print("GRID_CLIMATE_PLAN "+json.dumps(plan,allow_nan=False),flush=True)
        if len(grid)>MAX_GRID:raise ValueError("fixed climate query cap")
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
            fetched=list(ex.map(fetch_grid,grid))
        ledger=pd.DataFrame([m for m,_ in fetched]);ledger.to_csv(out/"grid_climate_ledger.csv",index=False)
        annual=pd.DataFrame([a for _,rows in fetched for a in rows],columns=ANNUAL_COLUMNS)
        annual.to_csv(out/"grid_annual_climate.csv",index=False)
        weather=station_changes(req,annual)
        weather.to_csv(out/"station_weather_changes.csv",index=False)
        report=dict(status="observed_fog_gridded_controls_and_repeated_cover",source_run=49048072597,
            plan=plan,climate_attribution=CLIMATE_ATTRIBUTION,weather_supported_stations=len(weather),
            climate_supported_cells=int(ledger.status.eq("supported").sum()),
            climate_blocked_cells=ledger.loc[ledger.status.ne("supported"),"reason"].value_counts().to_dict(),
            npms_repeat_support=npsupport,panels=[],
            survey_attribution=[ukmanifest["attribution"],npmanifest["attribution"]])
        allrows=[]
        for radius,q0 in uk.items():
            for scope in ("multispecies_transect_like","all_ukbms"):
                a=q0[q0.multi] if scope.startswith("multi") else q0
                v=wide[wide.site.isin(a.site)]
                for m in (1,2):
                    d,r=screen_panel(v,a,weather,m,names,dict(source="UKBMS",radius_km=radius,scope=scope,season="annual"))
                    allrows.append(d);report["panels"].append(r)
                    print("GRID_CONTROL_PANEL "+json.dumps(r,allow_nan=False),flush=True)
        for radius,v0 in npvis.items():
            for season in ("spring","late_summer"):
                v=v0[v0.season.eq(season)].copy()
                for scope in ("verified_only","verified_or_plausible"):
                    cv,nlabels,nrows=cover_wide(v,occ,dom,scope=="verified_only")
                    sites=v[["site","station"]].drop_duplicates()
                    if sites.site.duplicated().any():raise ValueError("NPMS ambiguous station")
                    sites=sites[sites.site.isin(cv.site)]
                    for m in (1,2):
                        d,r=screen_panel(cv,sites,weather,m,npnames,
                            dict(source="NPMS",radius_km=radius,scope=scope,season=season))
                        r.update(valid_domin_labels=nlabels,selected_numeric_occurrence_rows=nrows)
                        allrows.append(d);report["panels"].append(r)
                        print("GRID_CONTROL_PANEL "+json.dumps(r,allow_nan=False),flush=True)
        pd.concat(allrows,ignore_index=True).to_csv(out/"survey_species_temporal_contrasts.csv",index=False)
    report["warning"]="Fog remains observed annual visibility-label rate, not gridded/modelled true exposure. ERA5 0.25-degree daily controls (total precipitation including snow) are reanalysis, not independent station measurements; shared assimilation and grid errors remain. No station-year missing-as-zero or switching source after results. NPMS cover is conditional on observed and mapped four-year positive records; no unlisted species treated as absence; seasonal visit selection uses metadata only; approximate Domin midpoints not exact cover. UKBMS indices are relative. Centered late-period change prediction does not predict absolute population trends. Same geography, no causal or multiplicity confirmation. No raw survey coordinates/IDs exported."
    (out/"summary.json").write_text(json.dumps(report,indent=2,allow_nan=False))
    print("GRID_CONTROL_SUMMARY "+json.dumps(report,allow_nan=False),flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--stations",required=True);p.add_argument("--out",required=True);a=p.parse_args()
    run(a.stations,a.out)
