"""V0.34 exact within-index composition diagnostic on V0.32 pairs."""
import argparse,json,pathlib,tempfile
import numpy as np
import pandas as pd
from kiri.fog_joint_candidate import FOCUS,common_sites,plan,contrasts
from kiri.fog_index_composition import audit
from kiri.fog_pair_capacity import graph_edges,evaluate_edges,species_support
from kiri.fog_climate_contrast import YEARS
from kiri.fog_monitoring import complete_indices,station_join
from kiri.fog_paired_biology import oriented_pairs
from scripts.uk_expanded_station_support import survey_geometry
from scripts.uk_monitoring_fog import acquire_tables,ids
from scripts.uk_pair_capacity_ceiling import no_dem_geometry
from scripts.uk_alternative_rasters import survey_elevations

def run(stations,prior,joint,out):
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
        if len(a)!=35 or a.station.nunique()!=14:raise ValueError("V0.32 common route replay")
        joint=pathlib.Path(joint)
        p=oriented_pairs(pd.read_csv(joint/"seasonal_stable_weather_weather_pairs.csv",dtype={"a":str,"b":str}))
        if len(p)!=6:raise ValueError("V0.32 pair count")
        prior_p=oriented_pairs(pd.read_csv(joint/"annual_stable_weather_weather_pairs.csv",dtype={"a":str,"b":str}))
        if set(zip(p.high,p.low))!=set(zip(prior_p.high,prior_p.low)):
            raise ValueError("annual/seasonal frozen pair identity")
        _,pp,_=plan(clim,graph_edges(clim,True),a,"stable_weather")
        if set(zip(p.high,p.low))!=set(zip(pp.high,pp.low)):raise ValueError("pair replay")
        old=pd.read_csv(joint/"joint_candidate_contrasts.csv",dtype={"sp":str})
        old=old[old.scheme.eq("seasonal")&old.design.eq("stable_weather")]
        if len(old)!=4:raise ValueError("V0.32 contrast roster")
        panels=[]
        for normalize in (False,True):
            z=contrasts(wide,a,p,normalize)
            v=z.merge(old[old.per_km.eq(normalize)],on="sp",suffixes=("","_prior"),validate="one_to_one")
            if len(v)!=2:raise ValueError("contrast keys")
            for col in ("early_mean","late_mean","early_median","late_median"):
                if not np.allclose(v[col],v[col+"_prior"],atol=1e-10,rtol=1e-9):raise ValueError("contrast replay "+col)
            for mode in ("global","pair_local"):
                r=audit(wide,a,p,mode,normalize)
                r["common_taxon_names"]=[names.get(k) for k in r["common_taxon_keys"]]
                if r["denominator_supported_pairs"]==len(p):
                    for x in r["results"]:
                        col=x["phase"]+"_mean"
                        target=float(z.loc[z.sp.eq(x["sp"]),col].iloc[0])
                        if not np.isclose(x["original_log1p_difference"]["mean"],target,atol=1e-10,rtol=1e-9):
                            raise ValueError("index decomposition original statistic replay")
                panels.append(r)
                print("INDEX_COMPOSITION_PANEL "+json.dumps(r,allow_nan=False),flush=True)
    report=dict(status="within_standardized_index_composition_diagnostic",source_runs=[49075722147,49079089917],
        original_pairs=6,common_routes=35,common_stations=14,panels=panels,
        survey_attribution=manifest["attribution"],
        warning="Arithmetic shares of sums of species-specific recorded UKBMS indices, not literal community abundance fractions. Same routes, years, and complete-index taxon denominator across the compared endpoints. Pair-local denominator varies among pairs. Selection conditions on joint availability and stable weather. Zero index is an actual reported zero; missing or invalid indices are not zero. No new fog-response candidates, no biological causation, no inference about actual recorder behavior. No raw route IDs, coordinates or station-level counts exported.")
    (out/"summary.json").write_text(json.dumps(report,indent=2,allow_nan=False))
    print("INDEX_COMPOSITION_SUMMARY "+json.dumps({k:v for k,v in report.items() if k!="panels"},allow_nan=False),flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("stations","prior","joint","out"):p.add_argument("--"+k,required=True)
    a=p.parse_args();run(a.stations,a.prior,a.joint,a.out)
