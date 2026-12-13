"""2021 independent station support census for within-ERA5-column fog contrasts.
No satellite data or model fitting yet. Outcome-blind metadata pair selection.
Same decoder as earlier station panels; retain unknowns, no fog-label enrichment."""
import argparse,concurrent.futures,io,json,pathlib
import numpy as np
import pandas as pd
from scripts import global_visibility as gv
from scripts.satellite_station_panel import inventory,REGION,block,heldout
from scripts.satellite_subgrid_audit import solar_regime
from kiri.global_index import native_ids
from kiri.station_pair_design import choose_pairs,distance_km
YEAR=2021
MAX_CELLS=120
def plan(out):
    out=pathlib.Path(out);out.mkdir(parents=True,exist_ok=True)
    with gv.session() as s:
        ids=inventory(s,YEAR);h=pd.read_csv(io.StringIO(gv.get(s,gv.HISTORY).text),dtype=str)
    h["id"]=h.USAF.str.zfill(6)+h.WBAN.str.zfill(5)
    h=h.rename(columns={"ELEV(M)":"elevation_m"})
    for k in ("LAT","LON","BEGIN","END","elevation_m"):h[k]=pd.to_numeric(h[k],errors="coerce")
    w,e,ss,n=REGION
    h=h[h.id.isin(ids)&h.LON.between(w,e)&h.LAT.between(ss,n)&h.elevation_m.between(-100,5000)&
        (h.BEGIN<=YEAR*10000+1231)&(h.END>=YEAR*10000+101)].drop_duplicates("id").copy()
    h["block"]=[block(x,y) for x,y in zip(h.LON,h.LAT)]
    # Keep all region blocks for support census; distinguish inherited heldout blocks.
    h["heldout_block"]=h.block.map(heldout)
    pairs,n_cells=choose_pairs(h,MAX_CELLS)
    if not pairs:raise RuntimeError("no geometry-eligible cells")
    keep={r[k] for r in pairs for k in ("station_a","station_b")}
    sites=h[h.id.isin(keep)][["id","LAT","LON","elevation_m","block","heldout_block"]].copy()
    sites["source_key"]=sites.id.map(ids);sites=sites.sort_values("id")
    pd.DataFrame(pairs).to_csv(out/"pair_plan.csv",index=False)
    sites.to_csv(out/"station_plan.csv",index=False)
    report=dict(status="outcome_blind_co_cell_geometry_plan",year=YEAR,regional_archive_stations=len(h),
        geometry_eligible_cells=n_cells,planned_pairs=len(pairs),planned_stations=len(sites),
        heldout_block_pairs=sum(heldout(r["block"]) for r in pairs),
        min_separation_km=4,max_elevation_difference_m=100)
    (out/"summary.json").write_text(json.dumps(report,indent=2));print(json.dumps(report))
def acquire(root,out,shard,nshards):
    root=pathlib.Path(root);out=pathlib.Path(out);out.mkdir(parents=True,exist_ok=True)
    d=pd.read_csv(root/"station_plan.csv",dtype={"id":str})
    if not 0<=shard<nshards:raise ValueError("shard")
    d=d.iloc[shard::nshards];gv.YEAR=YEAR;rows=[];ledger=[]
    def one(r):
        q,m=gv.process((r.source_key,r.block))
        q=q[q.STATION.astype(str).eq(r.id)].copy()
        q["cell"]=native_ids(q.LONGITUDE,q.LATITUDE)
        cid=int(native_ids(r.LON,r.LAT))
        # Verify actual observation location, not just inventory geometry.
        valid=q.cell.eq(cid)&q.ELEVATION.notna()&q.ELEVATION.between(r.elevation_m-100,r.elevation_m+100)
        valid &= (abs(q.LONGITUDE-r.LON)<=.03)&(abs(q.LATITUDE-r.LAT)<=.03)
        q=q[valid].copy();q["block"]=r.block;q["heldout_block"]=bool(r.heldout_block)
        m.update(matched_station=r.id,retained=len(q))
        return q,m
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
        tasks={ex.submit(one,r):r for r in d.itertuples(index=False)}
        for f in concurrent.futures.as_completed(tasks):
            r=tasks[f]
            try:q,m=f.result();rows.append(q)
            except Exception as e:m=dict(key=r.source_key,matched_station=r.id,status="failed",error=repr(e))
            ledger.append(m);print(json.dumps(m),flush=True)
    (out/"ledger.json").write_text(json.dumps(ledger,indent=2))
    if not rows:raise RuntimeError("no station observations")
    q=pd.concat(rows,ignore_index=True)
    if q.duplicated(["STATION","slot"]).any():raise ValueError("duplicate rows")
    q.to_csv(out/"hourly.csv.gz",index=False)
    n=sum(r["status"]=="ok" for r in ledger)
    report=dict(status="co_cell_hourly_archive",shard=shard,planned=len(d),successful=n,rows=len(q),labelled=int(q.fog.notna().sum()),fog=int(q.fog.eq(1).sum()))
    (out/"summary.json").write_text(json.dumps(report,indent=2));print(json.dumps(report))
    if n<.8*len(d):raise RuntimeError("insufficient station downloads")
def counts(d):
    return dict(pairs=len(d),days=int(d.slot.dt.date.nunique()),distinct_cells=int(d.cell.nunique()),
      distinct_station_pairs=int(d.pair_id.nunique()),fog_a=int(d.fog_a.eq(1).sum()),fog_b=int(d.fog_b.eq(1).sum()))
def audit(planroot,root,out,nshards):
    out=pathlib.Path(out);out.mkdir(parents=True,exist_ok=True)
    paths=sorted(pathlib.Path(root).rglob("hourly.csv.gz"))
    if len(paths)!=nshards:raise ValueError("missing station shards")
    d=pd.concat([pd.read_csv(p,dtype={"STATION":str}) for p in paths],ignore_index=True)
    d["slot"]=pd.to_datetime(d.slot,utc=True);d["time"]=pd.to_datetime(d.time,utc=True)
    if not d.slot.dt.year.eq(YEAR).all() or d.duplicated(["STATION","slot"]).any():raise ValueError("wrong year or duplicate")
    plan=pd.read_csv(pathlib.Path(planroot)/"pair_plan.csv",dtype={"station_a":str,"station_b":str})
    results=[];support=[]
    fields=["slot","time","cell","fog","LATITUDE","LONGITUDE","ELEVATION","visibility_m"]
    for r in plan.itertuples(index=False):
        a=d[d.STATION.eq(r.station_a)][fields];b=d[d.STATION.eq(r.station_b)][fields]
        q=a.merge(b,on="slot",suffixes=("_a","_b"),validate="one_to_one")
        if len(q):
            q["lag_min"]=(q.time_a-q.time_b).abs().dt.total_seconds()/60
            q["distance_km"]=[distance_km(x,y,u,v) for x,y,u,v in zip(q.LONGITUDE_a,q.LATITUDE_a,q.LONGITUDE_b,q.LATITUDE_b)]
            q["elev_diff_m"]=abs(q.ELEVATION_a-q.ELEVATION_b)
            q=q[q.cell_a.eq(r.cell)&q.cell_b.eq(r.cell)&q.lag_min.le(10)&q.distance_km.ge(4)&q.elev_diff_m.le(100)].copy()
        else:
            q=q.assign(lag_min=np.nan,distance_km=np.nan,elev_diff_m=np.nan)
        q["cell"]=r.cell;q["pair_id"]=r.station_a+":"+r.station_b;q["block"]=r.block
        q["heldout_block"]=heldout(r.block)
        q["known"]=q.fog_a.isin([0,1])&q.fog_b.isin([0,1])
        q["discordant"]=q.known&q.fog_a.ne(q.fog_b)
        support.append(dict(pair_id=r.station_a+":"+r.station_b,cell=int(r.cell),block=r.block,matched=len(q),
          known=int(q.known.sum()),discordant=int(q.discordant.sum())))
        results.append(q)
    q=pd.concat(results,ignore_index=True)
    if q.empty:raise RuntimeError("no temporally aligned station pairs")
    # Illumination must agree at both actual locations.
    for side in ("a","b"):
        tmp=q[["slot","LONGITUDE_"+side,"LATITUDE_"+side]].rename(columns={"LONGITUDE_"+side:"LONGITUDE","LATITUDE_"+side:"LATITUDE"})
        q["illumination_"+side]=solar_regime(tmp)
    q["illumination"]=np.where(q.illumination_a.eq(q.illumination_b),q.illumination_a,"mixed")
    # Fixed calendar subschedule supports a feasible future imagery comparison.
    q["scheduled_spectral_subset"]=q.slot.dt.day.isin([1,8,15,22])&q.slot.dt.hour.isin([0,6,12,18])
    reports={}
    for label,g in [("all_aligned",q),("labelled",q[q.known]),("discordant",q[q.discordant]),
                    ("discordant_inherited_heldout_blocks",q[q.discordant&q.heldout_block]),
                    ("discordant_fixed_192_slots",q[q.discordant&q.scheduled_spectral_subset])]:
        reports[label]={"all":counts(g),**{k:counts(v) for k,v in g.groupby("illumination")}}
    q.to_csv(out/"aligned_station_pairs.csv.gz",index=False)
    pd.DataFrame(support).to_csv(out/"pair_support.csv",index=False)
    report=dict(status="actual_co_cell_fog_contrast_support_not_satellite_skill",year=YEAR,planned_pairs=len(plan),
        labelled_records=int(d.fog.notna().sum()),planned_cells_with_any_aligned=int(q.cell.nunique()),groups=reports,
        note="Same coarse column and close report times, not verified distinct satellite pixels; case selection uses metadata only. Labels reuse original ISD decoder, not droplet truth. Full-year counts not annual representative fog frequency.")
    (out/"summary.json").write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--out",required=True);p.add_argument("--plan");p.add_argument("--shard",type=int);p.add_argument("--nshards",type=int,default=4);p.add_argument("--audit-root");a=p.parse_args()
    if a.plan and a.audit_root:audit(a.plan,a.audit_root,a.out,a.nshards)
    elif a.plan and a.shard is not None:acquire(a.plan,a.out,a.shard,a.nshards)
    else:plan(a.out)
