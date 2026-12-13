"""Survey-geometry expansion of the original British observed-fog roster."""
import argparse,concurrent.futures,io,json,pathlib,tempfile
import numpy as np
import pandas as pd
from pyproj import Transformer
from kiri.global_fog_regions import REGIONS,YEARS
from kiri.fog_monitoring import bng_precision,station_join,complete_indices
from scripts.global_visibility import session as isd_session,get,inventory,HISTORY
from scripts.global_fog_region_weather import one
from scripts.uk_monitoring_fog import acquire_tables,get_weather,grid_consistent,ids,metric_counts
from scripts.npms_monad_support import metadata_tables,monad_corner,geometry
from scripts.japan_inverse_environment import acquire_dem,sample
from scripts.inverse_sdm_real_pilot import session

MAX_NEW=256
YC=[str(y) for y in YEARS]

def roster(original):
    s=isd_session()
    avail={k.split("/")[-1].split(".")[0] for k in inventory(s)}
    h=pd.read_csv(io.StringIO(get(s,HISTORY).text),dtype=str)
    h["station"]=h.USAF.str.zfill(6)+h.WBAN.str.zfill(5)
    for c in ("LAT","LON","ELEV(M)","BEGIN","END"):
        h[c]=pd.to_numeric(h[c],errors="coerce")
    h=h[h.station.isin(avail)&h.BEGIN.le(20241231)&h.END.ge(20240101)].copy()
    h=h.rename(columns={"LAT":"lat","LON":"lon","ELEV(M)":"elevation"})
    cols=["lat","lon","elevation"]
    def stable(g):
        a=g[cols]
        return a.notna().all(axis=None) and (a.max()-a.min()).le([.02,.02,50]).all()
    dup=h[h.station.duplicated(keep=False)]
    bad={k for k,g in dup.groupby("station") if not stable(g)}
    w,e,s,n=REGIONS["british_isles"]
    h=h[~h.station.isin(bad)].drop_duplicates("station")
    h=h[h.lon.between(w+.25,e-.25)&h.lat.between(s+.25,n-.25)&h.elevation.between(-100,5000)]
    h=h[["station"]+cols].copy()
    old=original.set_index("station")
    cur=h[h.station.isin(old.index)].set_index("station")
    if (cur[cols]-old.loc[cur.index,cols]).abs().gt([.02,.02,50]).any(axis=None):
        raise ValueError("original station geometry drift")
    extra=h[~h.station.isin(old.index)].copy()
    q=pd.concat([original[["station"]+cols+YC],extra],ignore_index=True)
    if q.station.duplicated().any():raise ValueError("expanded station key")
    q["complete_weather"]=q[YC].notna().all(axis=1)
    return q,dict(original_stations=len(original),fresh_metadata_stations=len(h),
        original_missing_from_fresh_metadata=int((~old.index.isin(cur.index)).sum()),
        additional_metadata_stations=len(extra),expanded_roster=len(q))

def survey_geometry(root):
    t,_=acquire_tables("npms",root)
    _,inventory_id=metadata_tables(root)
    if inventory_id!="154":raise ValueError("official Inventory mapping unverified")
    s=t["sampleinfowithlatlong_2015to2025.csv"];l=t["locations_2015to2025.csv"]
    if len(s)!=27611 or s.id.isna().any() or s.id.duplicated().any():raise ValueError("NPMS keys")
    s["year"]=pd.to_datetime(s.date_start,errors="coerce",dayfirst=True,format="mixed").dt.year
    r=s[s.year.isin(YEARS)]
    if len(r)!=8938:raise ValueError("recent samples")
    q=r[r.monadCRS.str.upper().eq("OSGB")&r.country.eq("Britain")].copy()
    a=np.array([monad_corner(x) for x in q.monad],float).reshape(-1,2)
    q["east"]=a[:,0];q["north"]=a[:,1]
    q=q[np.isfinite(q[["east","north"]]).all(axis=1)].copy()
    lon=pd.to_numeric(q.LONGITUDE,errors="coerce");lat=pd.to_numeric(q.LATITUDE,errors="coerce")
    x,y=Transformer.from_crs(4326,27700,always_xy=True).transform(lon.to_numpy(),lat.to_numpy())
    q=q[(x>=q.east-10)&(x<=q.east+1010)&(y>=q.north-10)&(y<=q.north+1010)&q.location_id.isin(l.location_id)].copy()
    if len(q)!=7873:raise ValueError("V0.17 monad denominator")
    t,_=acquire_tables("ukbms_sites",root);s=t["ukbmssitelocationdata2024.csv"]
    if len(s)!=6082:raise ValueError("UKBMS denominator")
    s=s.assign(site=ids(s.Site_Number),east=pd.to_numeric(s.Easting,errors="coerce"),
        north=pd.to_numeric(s.Northing,errors="coerce"))
    if s.site.isna().any() or s.site.duplicated().any():raise ValueError("UKBMS keys")
    s["uncertainty"]=s.Gridreference.map(bng_precision)
    s["grid_consistent"]=grid_consistent(s,s.Gridreference)
    b=s[s.Survey_type.eq("UKBMS")&s.grid_consistent&s.uncertainty.le(500)&
        s.east.between(0,700000)&s.north.between(0,1300000)].copy()
    b["lon"],b["lat"]=Transformer.from_crs(27700,4326,always_xy=True).transform(b.east.to_numpy(),b.north.to_numpy())
    b=b[b.lat.between(49,60)&b.lon.between(-11,3)].copy()
    if len(b)!=3639:raise ValueError("V0.16 point denominator")
    return q,b

def survey_join(q,b,w,root,radius):
    return geometry(q,w,root,radius*1000),station_join(b,w,radius*1000)

def support(q,b,w,root,wide):
    rows=[]
    for radius in (5,10):
        a,c=survey_join(q,b,w,root,radius)
        p=a[a.reason.eq("")];v=c[c.reason.eq("")]
        inv=p[p.survey_id.eq("154")];comp=v[v.site.isin(wide.site)]
        rows.append(dict(radius_km=radius,npms_samples=len(p),npms_locations=int(p.location_id.nunique()),
            npms_stations=int(p.station.nunique()),npms_inventory_samples=len(inv),
            npms_inventory_locations=int(inv.location_id.nunique()),npms_inventory_stations=int(inv.station.nunique()),
            npms_blocks=metric_counts(a.loc[a.reason.ne(""),"reason"]),ukbms_sites=len(v),
            ukbms_stations=int(v.station.nunique()),ukbms_complete_index_sites=len(comp),
            ukbms_complete_index_stations=int(comp.station.nunique()),
            ukbms_complete_species_site_rows=int(wide.site.isin(comp.site).sum()),
            ukbms_blocks=metric_counts(c.loc[c.reason.ne(""),"reason"])))
    return rows

def run(original_path,out):
    out=pathlib.Path(out);out.mkdir(parents=True,exist_ok=True)
    original=get_weather(original_path)
    with tempfile.TemporaryDirectory() as tmp:
        root=pathlib.Path(tmp);q,b=survey_geometry(root)
        w,report=roster(original)
        eh=acquire_dem(session(),root)
        if eh!="c52cdf0e838909876ef0082c6b955a985e70accf13315f813519d0a68f380cca":raise ValueError("DEM digest")
        b["elevation"]=sample(root/"wc2.1_5m_elev.tif",b)
        b.loc[~b.elevation.between(-100,5000),"elevation"]=np.nan
        # Geometry only, before reading any annual-index values. All stations
        # remain in the nearest lookup, including unsupported/unacquired ones.
        a,c=survey_join(q,b,w.assign(complete_weather=True),root,10)
        useful=set(a.loc[a.reason.eq(""),"station"])|set(c.loc[c.reason.eq(""),"station"])
        new=w[w.station.isin(useful)&~w.station.isin(original.station)]
        report.update(geometry_useful_stations=len(useful),new_station_requests=len(new),
            new_station_year_requests=len(new)*4,inventory_code="154")
        print("EXPANDED_WEATHER_PLAN "+json.dumps(report,allow_nan=False),flush=True)
        (out/"plan.json").write_text(json.dumps(report,indent=2,allow_nan=False))
        if len(new)>MAX_NEW:
            report["status"]="blocked_fixed_acquisition_cap"
            (out/"summary.json").write_text(json.dumps(report,indent=2));return
        jobs=[(s,y) for s in new.itertuples(index=False) for y in YEARS]
        with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
            rows=list(ex.map(lambda k:one(*k),jobs))
        if rows:
            z=pd.DataFrame(rows)
            if len(z)!=len(jobs) or z.duplicated(["station","year"]).any():raise ValueError("station-year ledger")
            z.to_csv(out/"additional_station_years.csv",index=False)
            v=z.pivot(index="station",columns="year",values="rate").reindex(columns=YEARS)
            v.columns=YC
            for y in YC:
                idx=w.station.isin(v.index);w.loc[idx,y]=w.loc[idx,"station"].map(v[y])
            report.update(new_downloads=int(z.downloaded.sum()),new_supported_years=int(z.status.eq("supported").sum()))
        else:report.update(new_downloads=0,new_supported_years=0)
        w["complete_weather"]=w[YC].notna().all(axis=1)
        report.update(expanded_complete_weather_stations=int(w.complete_weather.sum()),
            newly_complete_weather_stations=int((w.complete_weather&~w.station.isin(original.station)).sum()))
        t,_=acquire_tables("ukbms_indices",root)
        x=t["ukbmssiteindices2024.csv"].rename(columns={"SITE_CODE":"site","SPECIES_CODE":"sp","YEAR":"year","SITE_INDEX":"value"})
        x["site"]=ids(x.site);x["year"]=pd.to_numeric(x.year,errors="coerce");x["value"]=pd.to_numeric(x.value,errors="coerce")
        wide=complete_indices(x)
        if len(wide)!=11853:raise ValueError("complete-index denominator")
        old=support(q,b,original,root,wide);fresh=support(q,b,w,root,wide)
        for o,n in zip(old,fresh):
            expected=(216,68,12,62,17) if o["radius_km"]==5 else (413,132,18,279,68)
            if tuple(o[k] for k in ("npms_samples","npms_locations","npms_stations","ukbms_sites","ukbms_complete_index_sites"))!=expected:
                raise ValueError("original survey support replay mismatch")
            print("EXPANDED_SURVEY_SUPPORT "+json.dumps(dict(old=o,expanded=n),allow_nan=False),flush=True)
        report.update(status="expanded_geometry_weather_support_only",old=old,expanded=fresh,
            warning="Survey-geography selection, not representative climate sample. All nearest stations considered before weather support, no extrapolated fog or missing-as-zero. No ecological effect or occupancy inference. No raw survey coordinates or IDs exported.")
        w.to_csv(out/"expanded_weather_stations.csv",index=False)
    (out/"summary.json").write_text(json.dumps(report,indent=2,allow_nan=False))
    print("EXPANDED_SUMMARY "+json.dumps(report,allow_nan=False),flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--stations",required=True);p.add_argument("--out",required=True)
    a=p.parse_args();run(a.stations,a.out)
