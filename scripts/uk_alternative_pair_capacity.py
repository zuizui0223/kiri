"""V0.31 alternate climatology sensitivity for all frozen UKBMS taxa."""
import argparse,json,pathlib,tempfile
import numpy as np
import pandas as pd
from kiri.fog_climate_contrast import pairs,evaluate,summary,YEARS
from kiri.fog_pair_capacity import graph_edges,matching,restrict,evaluate_edges,species_support
from kiri.fog_paired_biology import oriented_pairs
from kiri.fog_monitoring import station_join,complete_indices,compare
from scripts.uk_expanded_station_support import survey_geometry
from scripts.uk_monitoring_fog import acquire_tables,ids
from scripts.uk_pair_capacity_ceiling import no_dem_geometry
from scripts.uk_alternative_rasters import sample_climate,survey_elevations

FOCUS={"Aphantopus hyperantus","Maniola jurtina"}

def run(stations,out):
    out=pathlib.Path(out);out.mkdir(parents=True,exist_ok=True)
    w=pd.read_csv(stations,dtype={"station":str})
    if len(w)!=237 or w.station.duplicated().any():raise ValueError("station roster")
    w["complete_weather"]=w[YEARS].notna().all(axis=1)
    if int(w.complete_weather.sum())!=115:raise ValueError("weather denominator")
    clim,climate_ledger=sample_climate(w)
    (out/"climate_ledger.json").write_text(json.dumps(climate_ledger,indent=2,allow_nan=False))
    clim.to_csv(out/"public_station_climate.csv",index=False)
    result=dict(status="alternative_climate_support_only",source_run=49048072597,
        climate_supported=len(clim),focus_species=sorted(FOCUS),panels=[])
    def finish():
        result["warning"]="Separate post-diagnostic sensitivity: CHELSA v2.1 1981-2010 native 30arcsec climate, Copernicus GLO90 surface elevation averaged over 5arcmin cells; not exact WorldClim V0.28 replication. Unknowns blocked, no substitute weather models or imputed index. Same survey data and overlapping designs, not independent confirmation or occupancy. No raw survey coordinates or IDs exported."
        (out/"summary.json").write_text(json.dumps(result,indent=2,allow_nan=False))
        print("ALT_SUMMARY "+json.dumps(result,allow_nan=False),flush=True)
    if len(clim)<12:
        result["status"]="blocked_climate_acquisition";finish();return
    with tempfile.TemporaryDirectory() as tmp:
        p=pathlib.Path(tmp);_,b=survey_geometry(p)
        # Only candidate routes within original 10km geometry can enter the
        # final gate. Keep the entire station roster in every nearest lookup.
        b=no_dem_geometry(b,w,10000)
        if len(b)!=475:raise ValueError("V0.30 optimistic geometry replay")
        b["elevation"],dem_ledger=survey_elevations(b,p)
        (out/"dem_ledger.json").write_text(json.dumps(dem_ledger,indent=2,allow_nan=False))
        result.update(dem_requested_tiles=len(dem_ledger),
            dem_supported_tiles=sum(x["status"]=="supported" for x in dem_ledger),
            routes_with_dem=int(b.elevation.notna().sum()),optimistic_routes=len(b))
        b["length"]=pd.to_numeric(b.Length,errors="coerce");b["sections"]=pd.to_numeric(b.N_sections,errors="coerce")
        designs={};graphs={};sites={}
        for radius in (5,10):
            s=station_join(b,w,radius*1000)
            sites[radius]=s[s.reason.eq("")].copy()
        for seasonal,label in ((False,"annual"),(True,"seasonal")):
            edges=graph_edges(clim,seasonal)
            if edges.empty:continue
            full=evaluate(clim,pairs(clim,seasonal))
            graphs[label]=evaluate_edges(clim,edges)
            for radius,s in sites.items():
                route=s[s.length.gt(0)&s.sections.gt(0)]
                n=route.groupby("station").site.nunique()
                target=matching(restrict(edges,set(n[n.ge(2)].index)))
                for kind,t in (("expanded_greedy",full),("route_geometry_maximum",evaluate(clim,target))):
                    fixed=oriented_pairs(t)
                    designs[label,radius,kind]=fixed
                    t.to_csv(out/f"{label}_{radius}km_{kind}_weather_pairs.csv",index=False)
                    print("ALT_PLAN "+json.dumps(dict(scheme=label,radius_km=radius,design=kind,
                        routes=len(s),weather=summary(t),stable_pairs=len(fixed)),allow_nan=False),flush=True)
        # Read outcomes only after all designs are fixed.
        t,manifest=acquire_tables("ukbms_indices",p)
        x=t["ukbmssiteindices2024.csv"].rename(columns={"SITE_CODE":"site","SPECIES_CODE":"sp","YEAR":"year","SITE_INDEX":"value","SPECIES":"name"})
        x["site"]=ids(x.site);x["year"]=pd.to_numeric(x.year,errors="coerce");x["value"]=pd.to_numeric(x.value,errors="coerce")
        wide=complete_indices(x)
        if len(wide)!=11853:raise ValueError("complete-index denominator")
        names=x.groupby("sp").name.agg(lambda z:sorted(set(z.dropna()))[0] if z.notna().any() else None).to_dict()
        recent=x[x.year.isin([2021,2022,2023,2024])&x.value.ge(0)&np.isfinite(x.value)]
        multi=recent.groupby(["site","year"]).sp.nunique().unstack().reindex(columns=[2021,2022,2023,2024]).fillna(0).ge(10).all(axis=1)
        rows=[];supports=[]
        for (label,radius,kind),fixed in designs.items():
            s=sites[radius].copy()
            s["multi"]=s.site.map(multi).eq(True)&s.sections.gt(0)&s.length.gt(0)
            for scope in ("multispecies_transect_like","all_ukbms"):
                a=s[s.multi] if scope.startswith("multi") else s
                cap=species_support(wide,a,graphs[label],fixed)
                d=compare(wide,a,fixed,False)
                key=dict(scheme=label,radius_km=radius,design=kind,scope=scope)
                if len(d):
                    v=d.merge(cap[["sp","fixed_supported_pairs"]],on="sp",validate="one_to_one")
                    if not v.pairs.eq(v.fixed_supported_pairs).all():raise ValueError("capacity count")
                for z in (d,cap):
                    if "sp" not in z:z["sp"]=pd.Series(dtype=str)
                    z["species_name"]=z.sp.map(names)
                    z["focus"]=z.species_name.isin(FOCUS)
                    for k,v in key.items():z[k]=v
                rows.append(d);supports.append(cap)
                focus=cap[cap.focus][["species_name","maximum_disjoint_stable_pairs","fixed_supported_pairs"]].to_dict("records")
                scores=d[d.focus].replace({np.nan:None}).to_dict("records") if len(d) else []
                r=dict(**key,sites=len(a),complete_index_sites=int(a.site.isin(wide.site).sum()),stable_fixed_pairs=len(fixed),
                    taxa=len(cap),possible_six=int(cap.maximum_disjoint_stable_pairs.ge(6).sum()),
                    fixed_six=int(cap.fixed_supported_pairs.ge(6).sum()),
                    tested=int(d.get("status",pd.Series(dtype=str)).eq("tested").sum()),
                    signals=int(d.get("replicated_index_contrast",pd.Series(dtype=bool)).eq(True).sum()),
                    focus_capacity=focus,focus_results=scores)
                result["panels"].append(r);print("ALT_PANEL "+json.dumps(r,allow_nan=False),flush=True)
        if rows:pd.concat(rows,ignore_index=True).to_csv(out/"alternative_index_contrasts.csv",index=False)
        if supports:pd.concat(supports,ignore_index=True).to_csv(out/"alternative_pair_capacity.csv",index=False)
        result.update(status="alternative_climate_sensitivity",survey_attribution=manifest["attribution"])
    finish()

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--stations",required=True);p.add_argument("--out",required=True)
    a=p.parse_args();run(a.stations,a.out)
