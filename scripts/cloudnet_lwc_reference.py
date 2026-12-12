"""Retrieve LWC only when its exact categorize parent is pinned in V0.18.
Match the observed gate and UTC window. Amount validation is distinct from occurrence."""
import argparse,json,pathlib,tempfile,traceback
import numpy as np
import pandas as pd
import xarray as xr
from scripts.global_visibility import session,get
API="https://cloudnet.fmi.fi/api/files"
def run(inventory,pairroot,out,shard,nshards):
    out=pathlib.Path(out);out.mkdir(parents=True,exist_ok=True)
    cfg=json.loads(pathlib.Path(inventory).read_text())
    files=[r for r in cfg["files"] if r["status"]=="available"][shard::nshards]
    paths=sorted(pathlib.Path(pairroot).rglob("pairs.csv.gz"))
    if len(paths)!=4:raise ValueError("pinned V0.18 pairs required")
    data=pd.concat([pd.read_csv(p) for p in paths],ignore_index=True)
    data=data[data.model_support.eq(True)].copy();data["slot"]=pd.to_datetime(data.slot,utc=True)
    ledger=[];rows=[]
    for r in files:
        m=dict(site=r["site"],day=r["day"],categorize_uuid=r["uuid"],status="unavailable")
        try:
            s=session();items=get(s,API,params={"site":r["site"],"date":r["day"],"product":"lwc"}).json()
            if not isinstance(items,list):raise ValueError("LWC inventory schema")
            candidates=[]
            for item in items:
                if item.get("tombstoneReason"):continue
                meta=get(s,API+"/"+item["uuid"]).json()
                if r["uuid"] in meta.get("sourceFileIds",[]):candidates.append(meta)
            if not candidates:
                ledger.append(m);print(json.dumps(m),flush=True);continue
            if len(candidates)!=1:raise ValueError("ambiguous exact LWC child")
            f=candidates[0];m.update(lwc_uuid=f["uuid"],url=f["downloadUrl"],pid=f.get("pid"))
            with tempfile.TemporaryDirectory() as tmp:
                p=pathlib.Path(tmp)/"lwc.nc";p.write_bytes(get(s,f["downloadUrl"]).content)
                with xr.open_dataset(p) as ds:
                    if str(ds.attrs.get("file_uuid"))!=f["uuid"]:raise ValueError("UUID")
                    if ds.lwc.attrs.get("units") not in ("kg m-3","kg m^-3","kg m**-3"):raise ValueError("LWC units")
                    if ds.height.attrs.get("units")!="m" or ds.height.attrs.get("standard_name")!="height_above_mean_sea_level":raise ValueError("height datum")
                    h=np.asarray(ds.height.values,float);t=pd.DatetimeIndex(pd.to_datetime(ds.time.values,utc=True))
                    if not t.is_monotonic_increasing or t.has_duplicates:raise ValueError("time grid")
                    x=ds.lwc.transpose("time","height").values*1000
                    status=ds.lwc_retrieval_status.transpose("time","height").values
                    m["status_definition"]=str(ds.lwc_retrieval_status.attrs.get("definition",""))
                    q=data[data.categorize_uuid.eq(r["uuid"])].copy()
                    for row in q.itertuples():
                        j=int(np.argmin(abs(h-row.actual_height_msl_m)))
                        if abs(h[j]-row.actual_height_msl_m)>.01:raise ValueError("gate mismatch")
                        win=(t>=row.slot-pd.Timedelta(minutes=15))&(t<row.slot+pd.Timedelta(minutes=15))
                        if win.sum()!=row.time_samples:raise ValueError("window sample count mismatch")
                        v=x[win,j];st=status[win,j]
                        for name,codes in [("reliable_1",[1]),("sensitivity_1_2",[1,2])]:
                            use=np.isin(st,codes)&np.isfinite(v)&(v>0)
                            if use.sum()<5:continue
                            rows.append(dict(site=row.site,day=row.day,slot=row.slot.isoformat(),height_msl=row.actual_height_msl_m,
                                requested_agl_m=row.requested_agl_m,split=row.split,heldout_date=bool(row.heldout_date),case=name,
                                n_retrieved=int(use.sum()),n_window=int(win.sum()),observed_positive_lwc_g_m3=float(v[use].mean()),
                                model_gridmean_lwc_g_m3=row.lwc_g_m3,model_cloud_fraction=row.cloud_fraction,
                                categorize_uuid=r["uuid"],lwc_uuid=f["uuid"]))
            m.update(status="ok",rows=int(sum(v["lwc_uuid"]==f["uuid"] for v in rows)))
        except Exception as e:m.update(status="failed",error=repr(e),traceback=traceback.format_exc())
        ledger.append(m);(out/"ledger.json").write_text(json.dumps(ledger,indent=2));print(json.dumps({k:v for k,v in m.items() if k not in ("traceback","status_definition")}),flush=True)
    if rows:pd.DataFrame(rows).to_csv(out/"lwc_pairs.csv.gz",index=False)
    (out/"ledger.json").write_text(json.dumps(ledger,indent=2))
    report=dict(status="conditional_retrieved_amount_support_audit",planned=len(files),exact_products=sum(x["status"]=="ok" for x in ledger),rows=len(rows))
    (out/"summary.json").write_text(json.dumps(report,indent=2));print(json.dumps(report))
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--inventory",required=True);p.add_argument("--pairs",required=True);p.add_argument("--out",required=True);p.add_argument("--shard",type=int,required=True);p.add_argument("--nshards",type=int,default=4);a=p.parse_args();run(a.inventory,a.pairs,a.out,a.shard,a.nshards)
