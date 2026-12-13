"""PoMS source inventory. Geometry ceiling, not survey absence or response."""
import re
import numpy as np
import pandas as pd
from scripts.uk_monitoring_fog import bng_corner
from scripts.uk_pair_capacity_ceiling import no_dem_geometry

FOCUS=("Apis mellifera","Myathropa florea")
def norm(s):
    return re.sub(r"[^a-z0-9]","",str(s).casefold())

def col(d,aliases):
    a=[k for k in d if norm(k) in aliases]
    return a[0] if len(a)==1 else None

def inventory(tables,stations,weather):
    meta=[];sample_tables=[];focal=[];focal_keys=[]
    for name,d in tables.items():
        sid=col(d,{"sampleid"});year=col(d,{"year","sampleyear"})
        grid=col(d,{"1kmsquare","x1kmsquare","gridreference","monad"})
        crs=col(d,{"sampleprojection","gridprojection","monadcrs","projection"})
        tax=col(d,{"scientificname","species","speciesname","taxonname","binomial"})
        value=col(d,{"individualcount","count","abundance","numberofindividuals"})
        item=dict(file=name,rows=len(d),columns=list(d.columns),roles=dict(sample=sid,year=year,grid=grid,projection=crs,taxon=tax,count=value))
        if sid:
            item["unique_sample_keys"]=int(d[sid].nunique())
            item["missing_sample_keys"]=int(d[sid].isna().sum())
        if year:
            y=pd.to_numeric(d[year],errors="coerce")
            item["years"]={str(int(k)):int(v) for k,v in y[y.between(2017,2023)&y.eq(np.floor(y))].value_counts().sort_index().items()}
        if crs and d[crs].nunique()<=20:item["projection_labels"]={str(k):int(v) for k,v in d[crs].value_counts().items()}
        if all((sid,year,grid,crs)) and not tax:sample_tables.append((name,d,sid,year,grid,crs))
        if sid and tax:
            n=d[tax].astype("string").str.strip().str.split().str[:2].str.join(" ")
            for sp in FOCUS:
                q=d[n.eq(sp).fillna(False)]
                x=dict(file=name,species=sp,exact_binomial_rows=len(q),sample_keys=int(q[sid].nunique()))
                if value:
                    z=pd.to_numeric(q[value],errors="coerce")
                    x.update(nonnegative_numeric_rows=int((np.isfinite(z)&z.ge(0)).sum()),explicit_zero_rows=int(z.eq(0).sum()))
                focal.append(x)
                focal_keys.append((name,sp,set(q[sid].dropna().astype(str))))
        meta.append(item)
    result=dict(tables=meta,focal_inventory=focal,status="source_inventory_only",geometry=[])
    if len(sample_tables)!=1:
        result["geometry_blocker"]="unique sample table with explicit year/grid/projection not identified"
        return result
    name,d,sid,yr,grid,crs=sample_tables[0]
    q=d[[sid,yr,grid,crs]].copy();q.columns=["sample","year","grid","crs"]
    q=q.dropna(subset=["sample"]).drop_duplicates()
    q=q[~q["sample"].duplicated(keep=False)].copy()
    q["year"]=pd.to_numeric(q.year,errors="coerce")
    # Exact explicit BNG designation only; no Irish grid conversion guessed.
    supported_crs={"osgb","osgb36","osgb1936","britishnationalgrid","osgb1936britishnationalgrid","epsg27700","27700","bng"}
    q=q[q.crs.map(norm).isin(supported_crs)&q.year.between(2017,2023)&q.year.eq(np.floor(q.year))].copy()
    coords=np.array([bng_corner(x) for x in q.grid],float).reshape(-1,3)
    q["east"]=coords[:,0];q["north"]=coords[:,1];q["size"]=coords[:,2]
    q=q[q["size"].eq(1000)&np.isfinite(q[["east","north"]]).all(axis=1)].copy()
    result["sample_table"]=name;result["explicit_bng_monad_samples"]=len(q)
    original_keys=set(d[sid].dropna().astype(str))
    result["focal_sample_key_overlap"]=[dict(file=f,species=sp,keys=len(keys),keys_in_sample_table=len(keys&original_keys)) for f,sp,keys in focal_keys]
    if not len(q):
        result["geometry_blocker"]="no unambiguous BNG monad rows; inspect official schema"
        return result
    if len(stations)!=237 or stations.station.duplicated().any():raise ValueError("frozen nearest-station roster")
    if weather.duplicated(["station","year"]).any():raise ValueError("weather keys")
    w=stations.assign(complete_weather=True)
    for radius in (5,10):
        g=no_dem_geometry(q,w,radius*1000,monad=True)
        j=g.merge(weather[["station","year"]],on=["station","year"],validate="many_to_one")
        result["geometry"].append(dict(radius_km=radius,geometry_samples=len(g),geometry_monads=int(g.grid.nunique()),
            geometry_stations=int(g.station.nunique()),archived_same_year_samples=len(j),
            archived_same_year_monads=int(j.grid.nunique()),archived_same_year_stations=int(j.station.nunique()),
            years={str(int(k)):int(v) for k,v in j.year.value_counts().sort_index().items()},
            explicit_focal_overlap=[dict(file=f,species=sp,geometry_sample_keys=len(keys&set(g["sample"].astype(str))),
                archived_same_year_sample_keys=len(keys&set(j["sample"].astype(str)))) for f,sp,keys in focal_keys]))
    result["status"]="source_and_optimistic_geometry_inventory"
    return result
