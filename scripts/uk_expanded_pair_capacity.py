"""Expanded climate-pair support audit and unchanged V0.16 UKBMS gate.

All survey-site tables remain ephemeral. Only public station weather pairs,
aggregate species support and eligible contrast results are exported.
"""
import argparse,json,pathlib,tempfile,zipfile
import numpy as np
import pandas as pd
from kiri.fog_climate_contrast import pairs,evaluate,summary,YEARS
from kiri.fog_pair_capacity import graph_edges,matching,restrict,evaluate_edges,species_support
from kiri.fog_paired_biology import oriented_pairs
from kiri.fog_monitoring import station_join,complete_indices,compare
from scripts.uk_expanded_station_support import survey_geometry
from scripts.npms_monad_support import geometry
from scripts.uk_monitoring_fog import acquire_tables,ids
from scripts.japan_inverse_environment import acquire_dem,sample
from scripts.inverse_sdm_real_pilot import climate,session

def climate_table(w,p):
    ch=climate(session(),p)
    if ch!="8099ed250162d4698b7dcbb1b85dd0c2a83e5db555ac76f626940cd4db2c2268":raise ValueError("climate digest")
    with zipfile.ZipFile(p/"worldclim.zip") as z:
        for k in (15,17):
            n=f"wc2.1_5m_bio_{k}.tif"
            a=[x for x in z.namelist() if pathlib.PurePosixPath(x).name==n]
            if len(a)!=1:raise ValueError("WorldClim member")
            (p/n).write_bytes(z.read(a[0]))
    q=w[w.complete_weather].copy()
    q["study_region"]="british_isles"
    for n,k in (("temperature",1),("precipitation",12),("precip_seasonality",15),("precip_driest_quarter",17)):
        q[n]=sample(p/f"wc2.1_5m_bio_{k}.tif",q)
    q=q[q.temperature.between(-90,65)&q.precipitation.between(0,20000)&q.elevation.between(-100,5000)].copy()
    q.loc[~q.precip_seasonality.between(0,1000),"precip_seasonality"]=np.nan
    q.loc[~q.precip_driest_quarter.between(0,10000),"precip_driest_quarter"]=np.nan
    return q

def replay(q,old,pairroot):
    old=q[q.station.isin(old.station)].copy()
    for seasonal,fn in [(False,"annual_climate_pairs.csv"),(True,"annual_plus_seasonality_pairs.csv")]:
        x=evaluate(old,pairs(old,seasonal))
        y=pd.read_csv(pathlib.Path(pairroot)/fn,dtype={"a":str,"b":str})
        y=y[y.study_region.eq("british_isles")]
        if set(zip(x.a,x.b))!=set(zip(y.a,y.b)):raise ValueError("original pair replay")
        z=x.merge(y,on=["a","b"],suffixes=("","_prior"),validate="one_to_one")
        for k in ("early_difference","late_difference"):
            if not np.allclose(z[k],z[k+"_prior"],atol=1e-12,rtol=1e-9):raise ValueError("original orientation replay")

def inventory_capacity(m,attrs,edges,fixed):
    # Same habitat, season, and location in both phases. This is only
    # protocol/geometry support, not plant cover or species absence.
    a=attrs[attrs.caption.eq("NPMS Habitat")][["sample_id","text_value"]].dropna().drop_duplicates()
    a=a[~a.sample_id.duplicated(keep=False)].rename(columns={"sample_id":"id","text_value":"habitat"})
    x=m[m.survey_id.eq("154")].merge(a,on="id",validate="one_to_one")
    x=x[x.habitat.ne("Not in scheme")].copy()
    dt=pd.to_datetime(x.date_start,dayfirst=True,format="mixed",errors="coerce")
    x=x[dt.dt.month.between(4,9)].copy()
    x["season"]=np.where(dt.loc[x.index].dt.month.le(6),"spring","late_summer")
    x["phase"]=np.where(x.year.le(2022),"early","late")
    k=["station","location_id","habitat","season"]
    a=x.groupby(k).phase.nunique()
    a=a[a.eq(2)].reset_index()
    out=[]
    for (hab,season),g in a.groupby(["habitat","season"],sort=True):
        n=g.groupby("station").location_id.nunique()
        ids=set(n[n.ge(2)].index)
        z=restrict(edges,ids)
        out.append(dict(habitat=hab,season=season,locations=int(g.location_id.nunique()),
            stations_with_two_repeat_locations=len(ids),maximum_stable_pairs=len(matching(z[z.stable])),
            fixed_supported_pairs=len(restrict(fixed,ids))))
    return out

def run(stationpath,originalpath,pairroot,out):
    out=pathlib.Path(out);out.mkdir(parents=True,exist_ok=True)
    w=pd.read_csv(stationpath,dtype={"station":str});old=pd.read_csv(originalpath,dtype={"station":str})
    if len(w)!=237 or len(old)!=128 or w.station.duplicated().any():raise ValueError("station roster")
    w["complete_weather"]=w[YEARS].notna().all(axis=1)
    if int(w.complete_weather.sum())!=115:raise ValueError("V0.19 denominator")
    with tempfile.TemporaryDirectory() as tmp:
        p=pathlib.Path(tmp);q,b=survey_geometry(p)
        if acquire_dem(session(),p)!="c52cdf0e838909876ef0082c6b955a985e70accf13315f813519d0a68f380cca":raise ValueError("DEM digest")
        clim=climate_table(w,p);replay(clim,old,pairroot)
        b["elevation"]=sample(p/"wc2.1_5m_elev.tif",b)
        b.loc[~b.elevation.between(-100,5000),"elevation"]=np.nan
        b["length"]=pd.to_numeric(b.Length,errors="coerce")
        b["sections"]=pd.to_numeric(b.N_sections,errors="coerce")
        # Weather and route geometry are evaluated before opening index values.
        designs={};graphs={};sites={};plant={}
        for seasonality,label in [(False,"annual"),(True,"seasonal")]:
            edges=graph_edges(clim,seasonality)
            full=evaluate(clim,pairs(clim,seasonality))
            graphs[label]=evaluate_edges(clim,edges)
            for radius,expected in [(5,121),(10,456)]:
                s=station_join(b,w,radius*1000);s=s[s.reason.eq("")].copy()
                if len(s)!=expected:raise ValueError("V0.19 survey geometry")
                sites[radius]=s
                plant[radius]=geometry(q,w,p,radius*1000)
                plant[radius]=plant[radius][plant[radius].reason.eq("")].copy()
                route=s[s.length.gt(0)&s.sections.gt(0)].copy()
                n=route.groupby("station").site.nunique()
                targeted=matching(restrict(edges,set(n[n.ge(2)].index)))
                for kind,t in [("expanded_greedy",full),("route_geometry_maximum",evaluate(clim,targeted))]:
                    fixed=oriented_pairs(t)
                    designs[label,radius,kind]=fixed
                    t.to_csv(out/f"{label}_{radius}km_{kind}_weather_pairs.csv",index=False)
                    print("CAPACITY_PLAN "+json.dumps(dict(scheme=label,radius_km=radius,design=kind,
                        eligible_edges=len(edges),weather=summary(t),stable_pairs=len(fixed)),allow_nan=False),flush=True)
        t,um=acquire_tables("ukbms_indices",p)
        x=t["ukbmssiteindices2024.csv"].rename(columns={"SITE_CODE":"site","SPECIES_CODE":"sp","YEAR":"year","SITE_INDEX":"value","SPECIES":"name"})
        x["site"]=ids(x.site);x["year"]=pd.to_numeric(x.year,errors="coerce");x["value"]=pd.to_numeric(x.value,errors="coerce")
        wide=complete_indices(x)
        if len(wide)!=11853:raise ValueError("index denominator")
        names=x.groupby("sp").name.agg(lambda z:sorted(set(z.dropna()))[0] if z.notna().any() else None).to_dict()
        recent=x[x.year.isin([2021,2022,2023,2024])&x.value.ge(0)&np.isfinite(x.value)]
        multi=recent.groupby(["site","year"]).sp.nunique().unstack().reindex(columns=[2021,2022,2023,2024]).fillna(0).ge(10).all(axis=1)
        t,nm=acquire_tables("npms",p);attrs=t["sampleattributes_2015to2025.csv"]
        summaries=[];rows=[];supports=[];plantrows=[]
        for (label,radius,kind),fixed in designs.items():
            s=sites[radius].copy();s["multi"]=s.site.map(multi).eq(True)&s.sections.gt(0)&s.length.gt(0)
            if len(s[s.site.isin(wide.site)])!={5:38,10:115}[radius]:raise ValueError("complete geometry replay")
            for scope in ("multispecies_transect_like","all_ukbms"):
                a=s[s.multi] if scope.startswith("multi") else s
                cap=species_support(wide,a,graphs[label],fixed)
                d=compare(wide,a,fixed,False)
                if len(d) and not set(d.sp)<=set(cap.sp):raise ValueError("capacity family")
                if len(d):
                    v=d.merge(cap[["sp","fixed_supported_pairs"]],on="sp",validate="one_to_one")
                    if not v.pairs.eq(v.fixed_supported_pairs).all():raise ValueError("fixed pair count replay")
                key=dict(scheme=label,radius_km=radius,design=kind,scope=scope)
                for z in (d,cap):
                    if "sp" not in z:z["sp"]=pd.Series(dtype=str)
                    z["species_name"]=z.sp.map(names)
                    for k,v in key.items():z[k]=v
                rows.append(d);supports.append(cap)
                r=dict(**key,stable_fixed_pairs=len(fixed),taxa_in_cohort=len(cap),
                    taxa_possible_climate_six=int(cap.maximum_disjoint_climate_pairs.ge(6).sum()),
                    taxa_possible_stable_six=int(cap.maximum_disjoint_stable_pairs.ge(6).sum()),
                    maximum_pairs_any_species=int(cap.maximum_disjoint_stable_pairs.max()) if len(cap) else 0,
                    taxa_fixed_six=int(cap.fixed_supported_pairs.ge(6).sum()),
                    tested=int(d.get("status",pd.Series(dtype=str)).eq("tested").sum()),
                    signals=int(d.get("replicated_index_contrast",pd.Series(dtype=bool)).eq(True).sum()))
                summaries.append(r);print("CAPACITY_PANEL "+json.dumps(r,allow_nan=False),flush=True)
            pp=inventory_capacity(plant[radius],attrs,graphs[label],fixed)
            pr=dict(scheme=label,radius_km=radius,design=kind,habitat_seasons=len(pp),
                max_stable_pairs=max((x["maximum_stable_pairs"] for x in pp),default=0),
                max_fixed_pairs=max((x["fixed_supported_pairs"] for x in pp),default=0))
            print("CAPACITY_NPMS "+json.dumps(pr),flush=True)
            plantrows.extend(dict(scheme=label,radius_km=radius,design=kind,**v) for v in pp)
    pd.concat(rows,ignore_index=True).to_csv(out/"fixed_butterfly_contrasts.csv",index=False)
    pd.concat(supports,ignore_index=True).to_csv(out/"species_pair_capacity.csv",index=False)
    pd.DataFrame(plantrows).to_csv(out/"npms_habitat_capacity.csv",index=False)
    report=dict(status="survey_pair_capacity_and_frozen_contrasts",complete_weather_stations=115,
        climate_supported=len(clim),source_runs=[49015422983,49017050538,49048072597,49045897754],
        panels=summaries,attribution=[um["attribution"],nm["attribution"]],
        warning="All-graph maximum disjoint pairs are feasibility upper bounds, not tested effects or species-specific selected pairs. Fixed route-geometry design maximizes climate matching before opening biological values and before orienting on observed fog; no reassignment after outcomes. Same-source overlapping sensitivities, annual visibility-label rate not true plot fog. No absence or causal claim. NPMS habitat/season capacity only. No raw site coordinates or survey identifiers exported.")
    (out/"summary.json").write_text(json.dumps(report,indent=2,allow_nan=False))
    print("CAPACITY_SUMMARY "+json.dumps(report,allow_nan=False),flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("stations","original","pairs","out"):p.add_argument("--"+k,required=True)
    a=p.parse_args();run(a.stations,a.original,a.pairs,a.out)
