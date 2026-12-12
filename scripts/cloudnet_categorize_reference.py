"""Reconstruct original V0.14 reference from exact classification parents.
No latest-file fallback: source UUID and grid must match. No post-hoc cloudy dates.
"""
import argparse,json,pathlib,tempfile,traceback
import numpy as np
import pandas as pd
import xarray as xr
from scripts.global_visibility import session,get
from scripts.cloudnet_vertical_reference import scalar,HOURS,AGL,SITES
from kiri.cloudnet_labels import nearest_gates
from kiri.cloudnet_bits import reference
API="https://cloudnet.fmi.fi/api/files"

def extract(row):
    s=session();m=get(s,API+"/"+row["uuid"]).json()
    if m.get("uuid")!=row["uuid"]:raise ValueError("classification UUID mismatch")
    parents=[]
    for uid in m.get("sourceFileIds",[]):
        p=get(s,API+"/"+uid).json()
        if p.get("product",{}).get("id")=="categorize" and p.get("uuid")==uid:parents.append(p)
    if len(parents)!=1:raise ValueError(f"exact categorize parent count {len(parents)}")
    p=parents[0]
    with tempfile.TemporaryDirectory() as tmp:
        file=pathlib.Path(tmp)/"categorize.nc";file.write_bytes(get(s,p["downloadUrl"]).content)
        cls=pathlib.Path(tmp)/"classification.nc";cls.write_bytes(get(s,row["url"]).content)
        with xr.open_dataset(file) as ds,xr.open_dataset(cls) as cl:
            req={"category_bits","quality_bits","time","height","latitude","longitude","altitude"}
            if not req<=set(ds.variables):raise ValueError("categorize schema")
            if str(ds.attrs.get("file_uuid"))!=p["uuid"] or str(cl.attrs.get("file_uuid"))!=row["uuid"]:raise ValueError("file UUID")
            if not np.array_equal(ds.time.values,cl.time.values) or not np.array_equal(ds.height.values,cl.height.values):raise ValueError("parent grid mismatch")
            if ds.height.attrs.get("units")!="m" or ds.height.attrs.get("standard_name")!="height_above_mean_sea_level":raise ValueError("height metadata")
            lat,lon,elev=(scalar(ds,k) for k in ("latitude","longitude","altitude"))
            h=np.asarray(ds.height.values,float);t=pd.DatetimeIndex(pd.to_datetime(ds.time.values,utc=True))
            if not t.is_monotonic_increasing or t.has_duplicates:raise ValueError("time grid")
            c,q=[ds[k].transpose("time","height").values for k in ("category_bits","quality_bits")]
            # Source documentation is retained; check declared bit meanings when available.
            flags={k:{a:str(v) for a,v in ds[k].attrs.items() if a in ("definition","flag_masks","flag_meanings","long_name")} for k in ("category_bits","quality_bits")}
            primary=reference(c,q);strict=reference(c,q,True)
            gate,supported=nearest_gates(h,elev+AGL);rows=[]
            for hour in HOURS:
                stamp=pd.Timestamp(row["date"],tz="UTC")+pd.Timedelta(hours=hour)
                win=(t>=stamp-pd.Timedelta(minutes=15))&(t<stamp+pd.Timedelta(minutes=15));n=int(win.sum())
                if n<5:continue
                cadence=np.median(np.diff(t[win].asi8))/1e9
                if not 0<cadence<=120:continue
                for j,a in enumerate(AGL):
                    k=gate[j];v=primary[win,k] if supported[j] else np.full(n,np.nan);u=strict[win,k] if supported[j] else np.full(n,np.nan)
                    rows.append(dict(site=row["site"],split=SITES[row["site"]],slot=stamp.isoformat(),day=row["date"],
                      latitude=lat,longitude=lon,site_altitude_m=elev,requested_agl_m=a,
                      actual_height_msl_m=float(h[k]) if supported[j] else np.nan,time_samples=n,
                      valid=int(np.isfinite(v).sum()),positive=int((v==1).sum()),strict_valid=int(np.isfinite(u).sum()),
                      strict_positive=int((u==1).sum()),gate_supported=bool(supported[j]),
                      source_uuid=row["uuid"],categorize_uuid=p["uuid"]))
    return rows,dict(status="ok",site=row["site"],date=row["date"],uuid=row["uuid"],categorize_uuid=p["uuid"],pid=p.get("pid"),flags=flags,rows=len(rows),positives=sum(x["positive"] for x in rows))
def run(prior,out):
    out=pathlib.Path(out);out.mkdir(parents=True,exist_ok=True)
    f=list(pathlib.Path(prior).rglob("ledger.json"))
    if len(f)!=1:raise ValueError("pinned ledger required")
    selected=[r for r in json.loads(f[0].read_text()) if r["status"]=="ok" and r.get("uuid")]
    rows=[];ledger=[]
    for r in selected:
        try:x,m=extract(r);rows.extend(x)
        except Exception as e:m=dict(status="failed",site=r["site"],date=r["date"],uuid=r["uuid"],error=repr(e),traceback=traceback.format_exc())
        ledger.append(m);(out/"ledger.json").write_text(json.dumps(ledger,indent=2));print(json.dumps({k:v for k,v in m.items() if k not in ("flags","traceback")}),flush=True)
    if not rows:raise RuntimeError("no actual parent reference")
    d=pd.DataFrame(rows).sort_values(["site","slot","requested_agl_m"]);d.to_csv(out/"vertical_reference.csv.gz",index=False)
    groups={}
    for case,n,k in [("primary","valid","positive"),("strict","strict_valid","strict_positive")]:
        q=d[d[n]>=.5*d.time_samples]
        groups[case]=dict(rows=len(q),positive_windows=int((q[k]>0).sum()),by_split={s:dict(rows=len(g),positive_windows=int((g[k]>0).sum()),days=int(g.day.nunique()),sites=int(g.site.nunique())) for s,g in q.groupby("split")})
    report=dict(status="exact_parent_bitfield_reference_same_panel",planned=len(selected),successful=sum(x["status"]=="ok" for x in ledger),groups=groups)
    (out/"summary.json").write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))
    if report["successful"]<.8*len(selected):raise RuntimeError("insufficient exact-parent coverage")
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--prior",required=True);p.add_argument("--out",required=True);a=p.parse_args();run(a.prior,a.out)
