"""V0.35 frozen scale-identifiability diagnostic on V0.34 pairs."""
import argparse,json,pathlib,tempfile
import numpy as np
import pandas as pd
from kiri.fog_joint_candidate import FOCUS,common_sites,plan,contrasts
from kiri.fog_index_composition import audit
from kiri.fog_share_scale import evaluate
from kiri.fog_pair_capacity import graph_edges,evaluate_edges,species_support
from kiri.fog_climate_contrast import YEARS
from kiri.fog_monitoring import complete_indices,station_join
from kiri.fog_paired_biology import oriented_pairs
from scripts.uk_expanded_station_support import survey_geometry
from scripts.uk_monitoring_fog import acquire_tables,ids
from scripts.uk_pair_capacity_ceiling import no_dem_geometry
from scripts.uk_alternative_rasters import survey_elevations

def run(stations,prior,joint,composition,out):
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
        archived=json.loads((pathlib.Path(composition)/"summary.json").read_text())
        if archived["original_pairs"]!=6 or archived["common_routes"]!=35:
            raise ValueError("V0.34 source metadata")
        panels=[]
        for normalize in (False,True):
            z=contrasts(wide,a,p,normalize)
            v=z.merge(old[old.per_km.eq(normalize)],on="sp",suffixes=("","_prior"),validate="one_to_one")
            if len(v)!=2:raise ValueError("V0.32 keys")
            for col in ("early_mean","late_mean","early_median","late_median"):
                if not np.allclose(v[col],v[col+"_prior"],atol=1e-10,rtol=1e-9):raise ValueError("V0.32 replay")
            prior_panel=[x for x in archived["panels"] if x["mode"]=="pair_local" and x["per_km"]==normalize]
            if len(prior_panel)!=1:raise ValueError("V0.34 panel keys")
            baseline=audit(wide,a,p,"pair_local",normalize)
            target=prior_panel[0]
            if baseline["denominator_taxa_by_pair"]!=target["denominator_taxa_by_pair"] or baseline["paired_routes"]!=31:
                raise ValueError("V0.34 denominator replay")
            for x,y in zip(baseline["results"],target["results"]):
                if (x["sp"],x["phase"])!=(y["sp"],y["phase"]):raise ValueError("V0.34 result keys")
                for col in ("raw_index_difference","original_log1p_difference","share_difference","log_focal","log_total","log_share"):
                    if not np.isclose(x[col]["mean"],y[col]["mean"],atol=1e-10,rtol=1e-9):
                        raise ValueError("V0.34 numerical replay "+col)
            r=evaluate(wide,a,p,normalize)
            if r["denominator_taxa_by_pair"]!=target["denominator_taxa_by_pair"]:raise ValueError("scale roster mismatch")
            expected={(x["sp"],x["phase"]):x for x in target["results"]}
            for sp in r["results"]:
                for phase in sp["phases"]:
                    x=expected[sp["sp"],phase["phase"]]
                    if phase["original_reversals"]!=x["positive_share_negative_raw"] or not np.isclose(
                        phase["original_share"]["mean"],x["share_difference"]["mean"],atol=1e-10,rtol=1e-9):
                        raise ValueError("scale audit original share replay")
            panels.append(r)
            print("SHARE_SCALE_PANEL "+json.dumps(r,allow_nan=False),flush=True)
    report=dict(status="within_index_share_scale_identifiability",source_runs=[49075722147,49084496863],
        pairs=6,paired_routes=31,panels=panels,survey_attribution=manifest["attribution"],
        warning="Same data and pair-local fixed complete taxa as V0.34. Positive arbitrary species-specific rescaling identical at both endpoints of a pair, not an estimated calibration of actual species abundances. Marginal sign classes do not establish a single global weight vector achieving every pair/phase sign. Early reference weights are a fixed descriptive sensitivity, not detection corrections. No new species fit, no ecological causality or independent confirmation. No raw route, station-level biological index or recorder data exported.")
    (out/"summary.json").write_text(json.dumps(report,indent=2,allow_nan=False))
    print("SHARE_SCALE_SUMMARY "+json.dumps({k:v for k,v in report.items() if k!="panels"},allow_nan=False),flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("stations","prior","joint","composition","out"):p.add_argument("--"+k,required=True)
    a=p.parse_args();run(a.stations,a.prior,a.joint,a.composition,a.out)
