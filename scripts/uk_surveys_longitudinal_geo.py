"""Replay V0.22 survey endpoints with archived weather, then anomaly support.

No additional weather requests; same biological source releases and geometry.
No survey IDs, raw coordinates or species-site tables leave the runner.
"""
import argparse,json,pathlib,tempfile,ast
import numpy as np
import pandas as pd
from kiri.fog_longitudinal import YEARS,TRANSITIONS,consecutive,screen
from kiri.fog_longitudinal_anomaly import screen_anomaly
from kiri.fog_longitudinal_geo import audit
from kiri.fog_grid_climate import grid_center
from kiri.fog_monitoring import station_join
from kiri.npms_cover_temporal import clean_occurrences
from kiri.npms_longitudinal import annual_visits,visit_pairs,cover_differences
from scripts.uk_expanded_station_support import survey_geometry
from scripts.uk_monitoring_fog import acquire_tables,ids
from scripts.npms_monad_support import geometry
from scripts.japan_inverse_environment import acquire_dem,sample
from scripts.inverse_sdm_real_pilot import session
from scripts.uk_surveys_longitudinal import npms_geometry,phase_fog,support_only,covariate_changes,MAX_STATIONS

def run(stationpath,historypath,climatepath,priorpath,out):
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

    hist=pd.read_csv(historypath,dtype={"station":str})
    if len(req)!=76 or len(hist)!=456 or hist.duplicated(["station","year"]).any() or set(hist.station)!=set(req.station):
        raise ValueError("V0.22 weather keys")
    if int(hist.status.eq("supported").sum())!=411:raise ValueError("V0.22 historical support")
    if set(hist.year)!=set(range(2015,2021)) or not hist.groupby("station").size().eq(6).all():raise ValueError("year keys")
    fog=phase_fog(req,hist)
    if len(fog)!=552:raise ValueError("V0.22 fog transition replay")
    sup,use,pdata=support_only(panels,fog)
    if len(use)!=57:raise ValueError("V0.22 preclimate stations")
    annual=pd.read_csv(climatepath)
    if len(annual)!=476 or annual.duplicated(["grid_lat","grid_lon","year"]).any():raise ValueError("V0.22 annual climate keys")
    c=covariate_changes(annual)
    prior=pd.read_csv(priorpath,dtype={"sp":str},keep_default_na=False)
    keys=["source","radius_km","scope","season","min_sites_per_station","sp"]
    if len(prior)!=142 or prior.duplicated(keys).any() or int(prior.status.eq("tested").sum())!=101:
        raise ValueError("V0.23 result family")
    p=prior.set_index(keys)
    rows=[];replayed=0
    for meta,j,eligible in pdata:
        k=j[j.sp.isin(eligible)].merge(c,on=["grid_lat","grid_lon","year"],validate="many_to_one")
        for sp in eligible:
            q=k[k.sp.eq(sp)].copy()
            old=dict(sp=str(sp),status="blocked",reason="no_climate_support") if q.empty else screen_anomaly(q)
            pr=p.loc[tuple([meta[x] for x in keys[:-1]]+[str(sp)])]
            if old["status"]!=pr.status or old["reason"]!=pr.reason:raise ValueError("V0.23 status replay mismatch")
            replayed+=1
            if old["status"]!="tested":continue
            for v in ("beta_discovery","beta_validation_refit","mean_year_block_gain","total_gain_vs_centered_zero","median_block_gain"):
                if not np.isclose(float(pr[v]),old[v],rtol=1e-8,atol=1e-10):raise ValueError("V0.23 numeric replay "+v)
            if str(pr.longitudinal_anomaly_signal).lower()!=str(old["longitudinal_anomaly_signal"]).lower():
                raise ValueError("V0.23 signal replay")
            r=audit(q,old)
            r.update(meta,sp=str(sp),species_name=names[meta["source"]].get(sp))
            rows.append(r)
            print("GEO_ROW "+json.dumps(r,allow_nan=False),flush=True)
    if replayed!=142 or len(rows)!=101:raise ValueError("V0.23 replay denominator")
    d=pd.DataFrame(rows);d.to_csv(out/"species_geo_holdout.csv",index=False)
    report=dict(status="postdiagnostic_temporal_geographic_sensitivity",replayed=replayed,attempted=len(d),
        tested=int(d.status.eq("tested").sum()),old_signals=int(d.v023_signal.sum()),
        retained=int(d.get("frozen_signal_retained",pd.Series(False,index=d.index)).eq(True).sum()),
        panels=[])
    for key,g in d.groupby(keys[:-1],sort=True):
        r=dict(zip(keys[:-1],key))
        r.update(attempted=len(g),tested=int(g.status.eq("tested").sum()),
            heldout_positive=int(g.get("heldout_positive",pd.Series(False,index=g.index)).eq(True).sum()),
            old_signals=int(g.v023_signal.sum()),
            retained=int(g.get("frozen_signal_retained",pd.Series(False,index=g.index)).eq(True).sum()),
            blocked=g.loc[g.status.ne("tested"),"reason"].value_counts().to_dict())
        report["panels"].append(r)
    report["warning"]="Same previously inspected biological cohort. Spatial exclusion by 2-degree block, not distance-buffered independent geography. Late known covariate means and outcome means used for relative spatial evaluation, no late outcome in training. No independent replication, causal inference, occupancy, absolute forecast or p-values."
    (out/"summary.json").write_text(json.dumps(report,indent=2,allow_nan=False))
    print("GEO_SUMMARY "+json.dumps(report,allow_nan=False),flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("stations","history","climate","prior","out"):p.add_argument("--"+k,required=True)
    a=p.parse_args();run(a.stations,a.history,a.climate,a.prior,a.out)
