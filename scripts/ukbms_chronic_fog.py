"""V0.27 chronic survey index audit with ten-year observed station means."""
import argparse,json,pathlib,tempfile
import numpy as np
import pandas as pd
from kiri.fog_chronic_index import phase_records,screen,BASE
from kiri.fog_monitoring import station_join
from scripts.uk_expanded_station_support import survey_geometry
from scripts.uk_monitoring_fog import acquire_tables,ids
from scripts.japan_inverse_environment import acquire_dem,sample
from scripts.inverse_sdm_real_pilot import climate,session

def run(stations,history,out):
    out=pathlib.Path(out);out.mkdir(parents=True,exist_ok=True)
    w=pd.read_csv(stations,dtype={"station":str})
    h=pd.read_csv(history,dtype={"station":str})
    if len(w)!=237 or len(h)!=456 or h.duplicated(["station","year"]).any():raise ValueError("archive keys")
    z=h[h.status.eq("supported")].pivot(index="station",columns="year",values="rate").reindex(columns=range(2015,2021)).dropna()
    q=w.merge(z.mean(axis=1).rename("fog_early"),left_on="station",right_index=True,how="left",validate="one_to_one")
    q["fog_late"]=q[["2021","2022","2023","2024"]].mean(axis=1)
    q["complete_weather"]=q.fog_early.notna()&q[["2021","2022","2023","2024"]].notna().all(axis=1)
    if int(q.complete_weather.sum())!=51:raise ValueError("V0.26 decade cohort")
    q["block"]=[f"{int(np.floor(x/2))}:{int(np.floor(y/2))}" for x,y in zip(q.lon,q.lat)]
    if q.loc[q.complete_weather,"block"].nunique()!=14:raise ValueError("decade spatial blocks")
    with tempfile.TemporaryDirectory() as tmp:
        p=pathlib.Path(tmp);_,b=survey_geometry(p)
        s=session()
        if acquire_dem(s,p)!="c52cdf0e838909876ef0082c6b955a985e70accf13315f813519d0a68f380cca":raise ValueError("DEM digest")
        if climate(s,p)!="8099ed250162d4698b7dcbb1b85dd0c2a83e5db555ac76f626940cd4db2c2268":raise ValueError("climate digest")
        b["elevation"]=sample(p/"wc2.1_5m_elev.tif",b)
        b.loc[~b.elevation.between(-100,5000),"elevation"]=np.nan
        q["temperature"]=sample(p/"wc2.1_5m_bio_1.tif",q)
        q["precip"]=sample(p/"wc2.1_5m_bio_12.tif",q)
        q["log_precip"]=np.log1p(q.precip.where(q.precip.between(0,20000)))
        b["log_length"]=np.log(pd.to_numeric(b.Length,errors="coerce").where(lambda x:x.gt(0)))
        b["sections"]=pd.to_numeric(b.N_sections,errors="coerce")
        t,manifest=acquire_tables("ukbms_indices",p)
        x=t["ukbmssiteindices2024.csv"].rename(columns={"SITE_CODE":"site","SPECIES_CODE":"sp","YEAR":"year","SITE_INDEX":"value","SPECIES":"name"})
        if len(x)!=821300:raise ValueError("survey denominator")
        x["site"]=ids(x.site);x["year"]=pd.to_numeric(x.year,errors="coerce");x["value"]=pd.to_numeric(x.value,errors="coerce")
        x=x[x.year.between(2015,2024)&x.site.notna()&x.sp.notna()].copy()
        x=x[~x.duplicated(["site","sp","year"],keep=False)]
        x=x[np.isfinite(x.value)&x.value.ge(0)]
        names=x.groupby("sp").name.agg(lambda a:sorted(set(a.dropna()))[0] if a.notna().any() else None).to_dict()
        panels=[];rows=[]
        for radius in (5,10):
            # Rank all 237 original metadata sites BEFORE checking the 51
            # complete weather stations. No fallback to farther stations.
            m=station_join(b,q,radius*1000)
            m=m[m.reason.eq("")&np.isfinite(m.log_length)&m.sections.gt(0)].copy()
            m=m[["site","station","log_length"]].merge(q[["station","block","temperature","log_precip","elevation","lat","lon","fog_early","fog_late"]],on="station",validate="many_to_one")
            m=m[np.isfinite(m[BASE+["fog_early","fog_late"]]).all(axis=1)&m.temperature.between(-90,65)].copy()
            v=x[x.site.isin(m.site)]
            for scope in ("multispecies_transect_like","all_ukbms"):
                for complete in ("three_each","complete"):
                    a=phase_records(v,scope,complete).merge(m,on="site",validate="many_to_one")
                    for minimum in (1,2):
                        stat=a.groupby(["sp","station"]).agg(early=("early","mean"),late=("late","mean"),
                            log_length=("log_length","mean"),n_sites=("site","nunique")).reset_index()
                        stat=stat[stat.n_sites.ge(minimum)].merge(q[["station","block","temperature","log_precip","elevation","lat","lon","fog_early","fog_late"]],on="station",validate="many_to_one")
                        rr=[screen(g) for _,g in stat.groupby("sp",sort=True)]
                        key=dict(radius_km=radius,scope=scope,annual_support=complete,min_sites_per_station=minimum)
                        d=pd.DataFrame(rr,columns=None if rr else ["sp","status","reason"])
                        d["species_name"]=d.sp.map(names)
                        for k,u in key.items():d[k]=u
                        rows.append(d)
                        r=dict(**key,geometry_sites=len(m),matched_site_species=len(a),matched_sites=int(a.site.nunique()),
                            stations=int(stat.station.nunique()),species=len(d),tested=int(d.status.eq("tested").sum()),
                            signals=int(d.get("chronic_index_signal",pd.Series(dtype=bool)).eq(True).sum()),
                            blocked=d.loc[d.status.ne("tested"),"reason"].value_counts().to_dict())
                        panels.append(r);print("CHRONIC_PANEL "+json.dumps(r,allow_nan=False),flush=True)
    d=pd.concat(rows,ignore_index=True)
    d.to_csv(out/"chronic_index_contrasts.csv",index=False)
    report=dict(status="chronic_standardized_index_spatial_contrast",source_runs=[49048072597,49060310758,49066196647],
        complete_decade_stations=51,blocks=14,panels=panels,survey_attribution=manifest["attribution"],
        warning="New chronic spatial estimand, not annual changes or PA. Equal-site log-index averages over observed valid annual indices at same site/taxon in both phases; incomplete-year composition may differ, complete decade sensitivity. Relative indices, not true abundance. WorldClim baseline, observed reporting-label fog phase means, not microclimate; no new fog map. Held-out 2deg blocks and later years, same surveyed region and data source, no distance buffer or independent survey. Targeted protocols and land use/detection remain. No p-values or causal/occupancy conclusions.")
    (out/"summary.json").write_text(json.dumps(report,indent=2,allow_nan=False))
    print("CHRONIC_SUMMARY "+json.dumps(report,allow_nan=False),flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("stations","history","out"):p.add_argument("--"+k,required=True)
    a=p.parse_args();run(a.stations,a.history,a.out)
