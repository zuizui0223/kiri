"""Untouched 2020 calendar-only probability evaluation design.

No visibility values used for site/date selection. Exclude prior planned station
IDs, keep inherited spatial holdout blocks. Preserve missing labels and support.
"""
import argparse,concurrent.futures,hashlib,io,json,pathlib
import numpy as np
import pandas as pd
from scripts import global_visibility as gv
from scripts.satellite_station_panel import REGION,block,heldout,inventory
from scripts.satellite_subgrid_audit import solar_regime
from scripts.external_profile_benchmark import counts,enough

YEAR=2020
MAX_PER_STRATUM=8

def schedule():
    return pd.DatetimeIndex([pd.Timestamp(year=YEAR,month=m,day=d,hour=h,tz="UTC")
        for m in range(1,13) for d in (1,8,15,22) for h in (0,6,12,18)])

def choose(h):
    h=h.copy()
    h["block"]=[block(x,y) for x,y in zip(h.LON,h.LAT)]
    h=h[h.block.map(heldout)].copy()
    h["elev_class"]=np.where(h["ELEV(M)"]>=500,"high","low")
    h["rank"]=h.id.map(lambda x:hashlib.sha256(("kiri-v033:"+str(x)).encode()).hexdigest())
    return h.sort_values("rank").groupby(["block","elev_class"]).head(MAX_PER_STRATUM).copy()

def previous_ids(roots):
    forbidden=set()
    years=[]
    for path in roots:
        root=pathlib.Path(path)
        plan=json.loads((root/"plan.json").read_text());years.append(plan["year"])
        forbidden.update(str(r["id"]) for r in plan["sites"])
    if sorted(years)!=[2021,2022,2024]:raise ValueError("wrong pinned prior plans")
    return forbidden

def run(prior,out):
    out=pathlib.Path(out);out.mkdir(parents=True,exist_ok=True)
    forbidden=previous_ids(prior)
    with gv.session() as s:
        ids=inventory(s,YEAR)
        h=pd.read_csv(io.StringIO(gv.get(s,gv.HISTORY).text),dtype=str)
    h["id"]=h.USAF.str.zfill(6)+h.WBAN.str.zfill(5)
    for k in ("LAT","LON","BEGIN","END","ELEV(M)"):h[k]=pd.to_numeric(h[k],errors="coerce")
    w,e,ss,n=REGION
    h=h[h.id.isin(ids)&~h.id.isin(forbidden)&h.LON.between(w,e)&h.LAT.between(ss,n)&
       h["ELEV(M)"].between(-100,5000)&(h.BEGIN<=YEAR*10000+1231)&(h.END>=YEAR*10000+101)].drop_duplicates("id").copy()
    chosen=choose(h);slots=schedule()
    (out/"plan.json").write_text(json.dumps(dict(year=YEAR,excluded_prior_ids=len(forbidden),
        candidate_metadata_sites=len(h),sites=chosen[["id","block","elev_class","LAT","LON","ELEV(M)"]].to_dict("records"),
        schedule=slots.astype(str).tolist(),selection="metadata and calendar only"),indent=2,allow_nan=False))
    if len(chosen)<20:raise RuntimeError("insufficient new metadata stations")
    gv.YEAR=YEAR;rows=[];ledger=[]
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
        futures={ex.submit(gv.process,(ids[r.id],r.block)):r for r in chosen.itertuples()}
        for f in concurrent.futures.as_completed(futures):
            r=futures[f]
            try:
                d,m=f.result()
                d=d[d.STATION.eq(r.id)&d.slot.isin(slots)&d.LONGITUDE.between(w,e)&
                    d.LATITUDE.between(ss,n)&d.ELEVATION.between(-100,5000)].copy()
                d=d[[block(x,y)==r.block for x,y in zip(d.LONGITUDE,d.LATITUDE)]].copy() if len(d) else d
                d=d[(d.LATITUDE-r.LAT).abs().le(.03)&(d.LONGITUDE-r.LON).abs().le(.03)].copy()
                # Historical coordinates must still fall in the selected block;
                # do not substitute sites for missing or low-fog stations.
                d["block"]=r.block;d["heldout_block"]=True;d["split"]="test"
                rows.append(d);m.update(station=r.id,scheduled_rows=len(d))
            except Exception as exc:m=dict(key=ids[r.id],station=r.id,status="failed",error=repr(exc))
            ledger.append(m)
    pd.DataFrame(ledger).to_csv(out/"ledger.csv",index=False)
    if not rows:raise RuntimeError("no observations")
    d=pd.concat(rows,ignore_index=True)
    if d.duplicated(["STATION","slot"]).any() or set(d.STATION)&forbidden or not d.slot.dt.year.eq(YEAR).all():raise ValueError("panel identity")
    d["day"]=d.slot.dt.strftime("%Y-%m-%d")
    d["illumination"]=solar_regime(d)
    d.to_csv(out/"scheduled.csv.gz",index=False)
    q=d[d.fog.isin([0,1])].copy()
    q.to_csv(out/"labelled.csv.gz",index=False)
    report=dict(status="independent_calendar_label_support_not_probability_skill",year=YEAR,planned_sites=len(chosen),
         downloaded=sum(m["status"]=="ok" for m in ledger),scheduled_slots=len(slots),
         available_slots=int(q.slot.nunique()),counts=counts(q),regimes={})
    for regime in ("day","night","twilight"):
        a=q[q.illumination.eq(regime)]
        b=a[a.weather_code_available.eq(True)]
        report["regimes"][regime]=dict(counts=counts(a),minimum_label_gate=enough(a,30),
             explicit_weather_code_sensitivity=counts(b),gate_with_explicit_weather_code=enough(b,30))
    report["warning"]="Station/calendar conditional sample only; nominal solar elevation before actual scan matching. Preserve ambiguous labels. No event enrichment, calibration claim, representative land fraction or annual fog hours."
    (out/"summary.json").write_text(json.dumps(report,indent=2,allow_nan=False));print(json.dumps(report,allow_nan=False))
    if report["downloaded"]<.8*len(chosen) or report["available_slots"]<.8*len(slots):raise RuntimeError("insufficient station acquisition")
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--prior",required=True,nargs=3);p.add_argument("--out",required=True);a=p.parse_args();run(a.prior,a.out)
