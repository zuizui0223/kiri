"""Evaluate community composition on the pinned broad model-liquid field."""
import argparse,json,pathlib,time
import pandas as pd
from kiri.fog_grid_community import prep,run_panels
from scripts.japan_inverse_snapshot import plan,connect,relation,fetch_counts,SNAPSHOT

def run(env,planfile,out):
    out=pathlib.Path(out);out.mkdir(parents=True,exist_ok=True)
    m=json.loads(pathlib.Path(planfile).read_text());urls=plan()
    if m["snapshot"]!=SNAPSHOT or m["partitions"]!=urls:raise ValueError("pinned snapshot mismatch")
    cells=prep(pd.read_csv(env,dtype={k:str for k in ("cell_id","native_id","region","block","split")}))
    c=connect();rel,_=relation(c,urls);start=time.monotonic()
    raw=fetch_counts(c,rel);c.close()
    g=raw[raw.cell_id.isin(cells.cell_id)].copy()
    print("GRID_JOIN "+json.dumps(dict(records=int(g.raw_count.sum()),species=int(g.sp.nunique()),
        fine_cells=int(g.cell_id.nunique()),native_columns=int(cells.loc[cells.cell_id.isin(g.cell_id),"native_id"].nunique()),
        elapsed_s=round(time.monotonic()-start,1))),flush=True)
    results=[];summaries=[]
    for groups,weight,label in [
      (["dataset","grp"],"observer_day_count","primary_observer_day_broad"),
      (["dataset","grp"],"raw_count","raw_broad"),
      (["dataset","grp","taxorder"],"observer_day_count","observer_day_order")]:
        q=g[g[weight]>0].copy();q["panel_id"]=q[groups].astype(str).agg("|".join,axis=1)
        q=q.rename(columns={"cell_id":"station",weight:"n"})
        q=q.groupby(["panel_id","station","sp"],as_index=False).n.sum()
        r=run_panels(q,cells);r["analysis"]=label
        results.append(r)
        def flag(k):return int(r.get(k,pd.Series(dtype=bool)).eq(True).sum())
        def tested(k):return int(r.get(k,pd.Series(dtype=str)).eq("tested").sum())
        s=dict(analysis=label,counts=int(q.n.sum()),species=int(q.sp.nunique()),
            panels=len(r),tested_panels=tested("status"),total_positive_panels=flag("total_positive"),
            between_tested=tested("between_status"),between_positive=flag("between_positive"),
            within_tested=tested("within_status"),within_positive=flag("within_positive"),
            blocked=r.loc[r.status.eq("blocked"),"reason"].value_counts().to_dict() if "status" in r else {})
        summaries.append(s);print("GRID_MODEL "+json.dumps(s,allow_nan=False),flush=True)
        if "status" in r:
            for d in r[r.status.eq("tested")].to_dict("records"):
                print("GRID_TESTED "+json.dumps({k:(None if pd.isna(v) else v) for k,v in d.items()},allow_nan=False),flush=True)
    pd.concat(results,ignore_index=True).to_csv(out/"grid_community_panels.csv",index=False)
    report=dict(status="sampled_liquid_proxy_record_composition_only",source_run=49001033663,
        snapshot=SNAPSHOT,joined_records=int(g.raw_count.sum()),joined_species=int(g.sp.nunique()),
        joined_cells=int(g.cell_id.nunique()),models=summaries,
        warning="48-slot ERA5 liquid proxy, not observed fog. Equal native-column weighting does not eliminate habitat or observation confounding. Fine-cell within-column contrast is model terrain-query structure, not independently validated fine-scale fog. No occupancy, individual species confirmation, p-values or FDR.")
    (out/"summary.json").write_text(json.dumps(report,indent=2,allow_nan=False))
    print("GRID_SUMMARY "+json.dumps(report,allow_nan=False),flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--env",required=True);p.add_argument("--plan",required=True);p.add_argument("--out",required=True)
    a=p.parse_args();run(a.env,a.plan,a.out)
