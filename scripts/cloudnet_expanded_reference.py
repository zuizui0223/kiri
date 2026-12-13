"""New 2023 site/date panel. Inventory metadata before any categorize values.
No substitutions for missing dates, no selection based on cloud occurrence.
Direct categorize source, no classification-code conversion.
"""
import argparse,json,pathlib,tempfile,traceback
import numpy as np
import pandas as pd
import xarray as xr
from scripts.global_visibility import session,get
from scripts.cloudnet_vertical_reference import scalar
from kiri.cloudnet_labels import nearest_gates
from kiri.cloudnet_bits import reference
API="https://cloudnet.fmi.fi/api/files"

def plan(config,out):
    out=pathlib.Path(out);out.mkdir(parents=True,exist_ok=True)
    cfg=json.loads(pathlib.Path(config).read_text())
    rows=[]
    for site,role in cfg["sites"].items():
        for month in range(1,13):
            day=f'{cfg["year"]}-{month:02d}-{cfg["day_of_month"]:02d}'
            r=dict(site=site,split=role,day=day,heldout_date=month in cfg["heldout_months"],status="unavailable")
            try:
                m=get(session(),API,params={"site":site,"date":day,"product":"categorize"}).json()
                if not isinstance(m,list):raise ValueError("unexpected inventory response")
                m=[x for x in m if not x.get("tombstoneReason")]
                if len(m)==1:
                    f=m[0];r.update(status="available",uuid=f["uuid"],url=f["downloadUrl"],pid=f.get("pid"),version=f.get("version"),volatile=f.get("volatile"),filename=f.get("filename"))
                elif len(m)>1:raise ValueError("ambiguous latest file")
            except Exception as e:r.update(status="failed",error=repr(e))
            rows.append(r)
            print(json.dumps({k:v for k,v in r.items() if k!="url"}),flush=True)
    (out/"inventory.json").write_text(json.dumps(dict(config=cfg,files=rows),indent=2))
    report=dict(status="frozen_metadata_inventory",planned=len(rows),available=sum(r["status"]=="available" for r in rows),
                by_site={s:sum(r["status"]=="available" and r["site"]==s for r in rows) for s in cfg["sites"]})
    (out/"summary.json").write_text(json.dumps(report,indent=2));print(json.dumps(report))
    if report["available"]<30:raise RuntimeError("too few reference files")

def extract(row,cfg):
    with tempfile.TemporaryDirectory() as tmp:
        p=pathlib.Path(tmp)/"categorize.nc";p.write_bytes(get(session(),row["url"]).content)
        with xr.open_dataset(p) as ds:
            req={"category_bits","quality_bits","time","height","latitude","longitude","altitude"}
            if not req<=set(ds.variables) or str(ds.attrs.get("file_uuid"))!=row["uuid"]:raise ValueError("schema/UUID mismatch")
            if ds.height.attrs.get("units")!="m" or ds.height.attrs.get("standard_name")!="height_above_mean_sea_level":raise ValueError("height datum")
            lat,lon,elev=(scalar(ds,k) for k in ("latitude","longitude","altitude"))
            h=np.asarray(ds.height.values,float);t=pd.DatetimeIndex(pd.to_datetime(ds.time.values,utc=True))
            if not t.is_monotonic_increasing or t.has_duplicates:raise ValueError("time grid")
            c,q=[ds[k].transpose("time","height").values for k in ("category_bits","quality_bits")]
            flags={k:{a:str(v) for a,v in ds[k].attrs.items() if a in ("definition","flag_masks","flag_meanings","long_name")} for k in ("category_bits","quality_bits")}
            lab=reference(c,q);strict=reference(c,q,True)
            agl=np.asarray(cfg["agl_m"],float);gate,support=nearest_gates(h,elev+agl)
            rows=[]
            for hour in cfg["hours_utc"]:
                stamp=pd.Timestamp(row["day"],tz="UTC")+pd.Timedelta(hours=hour)
                win=(t>=stamp-pd.Timedelta(minutes=15))&(t<stamp+pd.Timedelta(minutes=15));n=int(win.sum())
                if n<5:continue
                cadence=np.median(np.diff(t[win].asi8))/1e9
                if not 0<cadence<=120:continue
                for j,a in enumerate(agl):
                    k=gate[j];v=lab[win,k] if support[j] else np.full(n,np.nan);u=strict[win,k] if support[j] else np.full(n,np.nan)
                    rows.append(dict(site=row["site"],split=row["split"],heldout_date=row["heldout_date"],slot=stamp.isoformat(),day=row["day"],
                        latitude=lat,longitude=lon,site_altitude_m=elev,requested_agl_m=a,
                        actual_height_msl_m=float(h[k]) if support[j] else np.nan,time_samples=n,
                        valid=int(np.isfinite(v).sum()),positive=int((v==1).sum()),strict_valid=int(np.isfinite(u).sum()),strict_positive=int((u==1).sum()),
                        gate_supported=bool(support[j]),categorize_uuid=row["uuid"]))
    return rows,flags

def run(inventory,out,shard,nshards):
    out=pathlib.Path(out);out.mkdir(parents=True,exist_ok=True)
    p=json.loads(pathlib.Path(inventory).read_text());cfg=p["config"]
    selected=[r for r in p["files"] if r["status"]=="available"][shard::nshards]
    rows=[];ledger=[]
    for r in selected:
        m={k:r[k] for k in ("site","day","split","uuid")};m["status"]="failed"
        try:
            v,flags=extract(r,cfg);rows.extend(v);m.update(status="ok",rows=len(v),positive=sum(x["positive"] for x in v),flags=flags)
        except Exception as e:m.update(error=repr(e),traceback=traceback.format_exc())
        ledger.append(m);(out/"ledger.json").write_text(json.dumps(ledger,indent=2));print(json.dumps({k:v for k,v in m.items() if k not in ("flags","traceback")}),flush=True)
    if not rows:raise RuntimeError("no actual reference rows")
    d=pd.DataFrame(rows).sort_values(["site","slot","requested_agl_m"]);d.to_csv(out/"vertical_reference.csv.gz",index=False)
    report=dict(status="new_reference_panel_not_calibrated",shard=shard,available=len(selected),success=sum(x["status"]=="ok" for x in ledger),rows=len(d),
        primary_supported=int((d.valid>=.5*d.time_samples).sum()),positive_windows=int(((d.valid>=.5*d.time_samples)&(d.positive>0)).sum()))
    (out/"summary.json").write_text(json.dumps(report,indent=2));print(json.dumps(report))
    if report["success"]<.8*len(selected):raise RuntimeError("insufficient available-file acquisition")
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--out",required=True);p.add_argument("--config");p.add_argument("--inventory");p.add_argument("--shard",type=int,default=0);p.add_argument("--nshards",type=int,default=4);a=p.parse_args()
    if a.config:plan(a.config,a.out)
    elif a.inventory and 0<=a.shard<a.nshards:run(a.inventory,a.out,a.shard,a.nshards)
    else:raise ValueError("provide config or inventory and valid shard")
