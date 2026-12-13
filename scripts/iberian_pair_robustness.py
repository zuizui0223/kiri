"""Reproduce frozen Western Iberian V0.14 panel, then audit pair sensitivity."""
import argparse,json,pathlib,tempfile
import pandas as pd
from scripts.global_fog_paired_biology import plan,fetch,partitions,connect,local_dem,acquire_dem,session
from kiri.fog_pair_robustness import audit

def run(station_csv,pairroot,prior_csv,out):
    out=pathlib.Path(out);out.mkdir(parents=True,exist_ok=True)
    p=plan(pairroot,"western_iberia")
    sites=pd.read_csv(station_csv,dtype={"station":str})
    if sites.station.duplicated().any():raise ValueError("station keys")
    ids=set().union(*(set(q.high)|set(q.low) for q in p.values()))
    if len(ids)!=19 or not ids<=set(sites.station):raise ValueError("frozen station roster")
    sites["usable"]=sites.station.isin(ids)
    with tempfile.TemporaryDirectory() as tmp:
        d=pathlib.Path(tmp);eh=acquire_dem(session(),d)
        if eh!="c52cdf0e838909876ef0082c6b955a985e70accf13315f813519d0a68f380cca":raise ValueError("DEM digest")
        dem=local_dem(sites[sites.usable],d)
    c=connect();urls=partitions("western_iberia")
    rel="read_parquet(["+",".join("'"+u+"'" for u in urls)+"],hive_partitioning=true)"
    c.register("station_table",sites[["station","lat","lon","elevation","usable"]])
    c.register("dem_table",dem)
    g=fetch(c,rel,"western_iberia");c.close()
    if len(g)!=10987 or g.sp.nunique()!=3822:raise ValueError("frozen record join differs")
    z=p["annual_climate"];ss=set(z.high)|set(z.low)
    a=g[g.grp.eq("vascular_other")&g.obs10.gt(0)&g.station.isin(ss)]
    a=a.groupby(["period","station","sp"],as_index=False).obs10.sum().rename(columns={"obs10":"n"})
    h=a[a.period.eq("historical")];n=a[a.period.eq("new")]
    if int(h.n.sum())!=20136 or int(n.n.sum())!=4682:raise ValueError("frozen panel counts differ")
    old=pd.read_csv(prior_csv,dtype={"sp":str})
    old=old[old.scheme.eq("annual_climate")&old.radius_km.eq(10)&old.group.eq("vascular_other")].copy()
    r,v=audit(z,h,n,old);v=v.merge(old[["sp","species_name"]],on="sp",validate="one_to_one")
    v.to_csv(out/"candidate_loo.csv",index=False)
    r.update(source_run=49043644071,region="western_iberia",snapshot="2026-09")
    (out/"summary.json").write_text(json.dumps(r,indent=2,allow_nan=False))
    print("PAIR_ROBUSTNESS "+json.dumps(r,allow_nan=False),flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("stations","pairs","prior","out"):p.add_argument("--"+k,required=True)
    a=p.parse_args();run(a.stations,a.pairs,a.prior,a.out)
