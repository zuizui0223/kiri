"""V0.32 common-support test of two frozen British butterfly candidates."""
import argparse,json,pathlib,tempfile
import numpy as np
import pandas as pd
from kiri.fog_joint_candidate import FOCUS,common_sites,plan,contrasts
from kiri.fog_pair_capacity import graph_edges,evaluate_edges,species_support
from kiri.fog_climate_contrast import YEARS
from kiri.fog_monitoring import complete_indices,station_join
from kiri.fog_paired_biology import oriented_pairs
from scripts.uk_expanded_station_support import survey_geometry
from scripts.uk_monitoring_fog import acquire_tables,ids
from scripts.uk_pair_capacity_ceiling import no_dem_geometry
from scripts.uk_alternative_rasters import survey_elevations

def run(stations,prior,out):
    out=pathlib.Path(out);out.mkdir(parents=True,exist_ok=True)
    root=pathlib.Path(prior)
    w=pd.read_csv(stations,dtype={"station":str})
    if len(w)!=237 or w.station.duplicated().any():raise ValueError("V0.19 station roster")
    w["complete_weather"]=w[YEARS].notna().all(axis=1)
    if int(w.complete_weather.sum())!=115:raise ValueError("four-year weather support")
    clim=pd.read_csv(root/"public_station_climate.csv",dtype={"station":str})
    if len(clim)!=115 or clim.station.duplicated().any() or set(clim.station)!=set(w.loc[w.complete_weather,"station"]):
        raise ValueError("V0.31 climate roster")
    cols=["lat","lon","elevation"]+YEARS
    if not np.allclose(clim.set_index("station")[cols],w.set_index("station").loc[clim.station,cols],rtol=1e-10,atol=1e-12):
        raise ValueError("archived weather drift")
    if not np.isfinite(clim[["temperature","precipitation","precip_seasonality","precip_driest_quarter"]]).all(axis=None):
        raise ValueError("V0.31 climate values")
    prior_dem=json.loads((root/"dem_ledger.json").read_text())
    if len(prior_dem)!=35 or not all(x["status"]=="supported" for x in prior_dem):
        raise ValueError("V0.31 DEM archive")
    expected={x["tile"]:x["sha256"] for x in prior_dem}
    with tempfile.TemporaryDirectory() as tmp:
        p=pathlib.Path(tmp);_,b=survey_geometry(p)
        b=no_dem_geometry(b,w,10000)
        if len(b)!=475:raise ValueError("optimistic route replay")
        b["elevation"],ledger=survey_elevations(b,p)
        (out/"dem_ledger.json").write_text(json.dumps(ledger,indent=2,allow_nan=False))
        got={x["tile"]:x.get("sha256") for x in ledger if x["status"]=="supported"}
        if got!=expected or not b.elevation.notna().all():
            raise ValueError("DEM source hash/coverage drift")
        b["length"]=pd.to_numeric(b.Length,errors="coerce");b["sections"]=pd.to_numeric(b.N_sections,errors="coerce")
        s=station_join(b,w,10000);s=s[s.reason.eq("")].copy()
        if len(s)!=455:raise ValueError("V0.31 route replay")
        t,manifest=acquire_tables("ukbms_indices",p)
        x=t["ukbmssiteindices2024.csv"].rename(columns={"SITE_CODE":"site","SPECIES_CODE":"sp","YEAR":"year","SITE_INDEX":"value","SPECIES":"name"})
        x["site"]=ids(x.site);x["year"]=pd.to_numeric(x.year,errors="coerce");x["value"]=pd.to_numeric(x.value,errors="coerce")
        wide=complete_indices(x)
        if len(wide)!=11853:raise ValueError("complete-index denominator")
        names=x.groupby("sp").name.agg(lambda z:sorted(set(z.dropna()))[0] if z.notna().any() else None).to_dict()
        if any(names.get(k)!=v for k,v in FOCUS.items()):raise ValueError("frozen taxa")
        recent=x[x.year.isin([2021,2022,2023,2024])&x.value.ge(0)&np.isfinite(x.value)]
        multi=recent.groupby(["site","year"]).sp.nunique().unstack().reindex(columns=[2021,2022,2023,2024]).fillna(0).ge(10).all(axis=1)
        s=s[s.site.map(multi).eq(True)&s.length.gt(0)&s.sections.gt(0)].copy()
        if len(s)!=84:raise ValueError("V0.31 multispecies roster")
        a=common_sites(wide[["site","sp"]],s)
        print("JOINT_COHORT "+json.dumps(dict(routes=len(a),stations=int(a.station.nunique())),allow_nan=False),flush=True)
        designs=[]
        for seasonal,label in ((True,"seasonal"),(False,"annual")):
            e=graph_edges(clim,seasonal)
            old=pd.read_csv(root/f"{label}_10km_route_geometry_maximum_weather_pairs.csv",dtype={"a":str,"b":str})
            old=oriented_pairs(old)
            cap=species_support(wide,s,evaluate_edges(clim,e),old)
            focus=cap[cap.sp.isin(FOCUS)]
            if len(focus)!=2 or not focus.maximum_disjoint_stable_pairs.eq(7).all():
                raise ValueError("V0.31 individual capacity replay")
            for mode in ("stable_weather","early_only"):
                # Use only the fixed joint availability roster and weather.
                d,fixed,info=plan(clim,e,a,mode)
                key=dict(scheme=label,design=mode)
                d.to_csv(out/f"{label}_{mode}_weather_pairs.csv",index=False)
                designs.append((key,fixed,info))
                print("JOINT_PLAN "+json.dumps(dict(**key,**info),allow_nan=False),flush=True)
        # Every plan has been fixed. Numeric indices are used only below.
        rows=[];panels=[]
        for key,fixed,info in designs:
            for normalize in (False,True):
                z=contrasts(wide,a,fixed,normalize)
                z["species_name"]=z.sp.map(FOCUS)
                for k,v in key.items():z[k]=v
                z["per_km"]=normalize
                rows.append(z)
                records=z.astype(object).where(pd.notna(z),None).to_dict("records")
                r=dict(**key,**info,per_km=normalize,tested=int(z.status.eq("tested").sum()),
                    positive_retained=int(z.get("positive_direction_retained",pd.Series(False,index=z.index)).eq(True).sum()),
                    species=records)
                panels.append(r);print("JOINT_PANEL "+json.dumps(r,allow_nan=False),flush=True)
        pd.concat(rows,ignore_index=True).to_csv(out/"joint_candidate_contrasts.csv",index=False)
    report=dict(status="postdiagnostic_joint_index_availability_sensitivity",source_run=49070702199,
        taxa=FOCUS,common_routes=len(a),common_stations=int(a.station.nunique()),panels=panels,
        survey_attribution=manifest["attribution"],
        warning="Two previously selected taxa, same UKBMS data, conditional on both having valid four-year indices at the same routes. Pairing uses availability and climate, no abundance magnitude/direction; availability can depend on ecology/detection. Stable-weather primary conditions on both weather periods; early-only sensitivity selects without later fog then checks orientation. No matching after biological outcomes. Same-source retrospective sensitivity, not independent geography/survey, occupancy, causal adaptation or formal significance. No raw survey IDs or coordinates exported.")
    (out/"summary.json").write_text(json.dumps(report,indent=2,allow_nan=False))
    print("JOINT_SUMMARY "+json.dumps({k:v for k,v in report.items() if k!="panels"},allow_nan=False),flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("stations","prior","out"):p.add_argument("--"+k,required=True)
    a=p.parse_args();run(a.stations,a.prior,a.out)
