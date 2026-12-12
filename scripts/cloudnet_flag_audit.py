"""Inspect pinned V0.14 classification files, not a new calibration or label rescue.
Compare full day vs frozen windows, raw classes vs QC and source flags.
"""
import argparse,concurrent.futures,json,pathlib,tempfile,traceback
import numpy as np
import pandas as pd
import xarray as xr
from scripts.global_visibility import session,get
from kiri.cloudnet_labels import liquid_reference,nearest_gates
from scripts.cloudnet_vertical_reference import scalar,HOURS,AGL

def hist(c,d,mask):
    x=np.asarray(c)[mask];y=np.asarray(d)[mask]
    ok=np.isfinite(x)&np.isfinite(y)
    if not ok.any():return {}
    a,b=np.unique(np.stack([x[ok],y[ok]],axis=1),axis=0,return_counts=True)
    return {f"{int(v[0])}:{int(v[1])}":int(n) for v,n in zip(a,b)}

def audit(row):
    s=session()
    with tempfile.TemporaryDirectory() as tmp:
        p=pathlib.Path(tmp)/"classification.nc";p.write_bytes(get(s,row["url"]).content)
        with xr.open_dataset(p) as d:
            c=d.target_classification.transpose("time","height").values
            st=d.detection_status.transpose("time","height").values
            t=pd.DatetimeIndex(pd.to_datetime(d.time.values,utc=True))
            h=np.asarray(d.height.values,float);e=scalar(d,"altitude")
            gate,support=nearest_gates(h,e+AGL)
            use=np.zeros(c.shape,bool)
            for hour in HOURS:
                tt=pd.Timestamp(row["date"],tz="UTC")+pd.Timedelta(hours=hour)
                m=(t>=tt-pd.Timedelta(minutes=15))&(t<tt+pd.Timedelta(minutes=15))
                use[np.ix_(m,gate[support])]=True
            low=np.broadcast_to((h>=e+150)&(h<=e+1450),c.shape)
            raw=np.isin(c,[1,3,5,7]);good=liquid_reference(c,st)==1
            flags={k:{a:str(d[k].attrs[a]) for a in ("flag_values","flag_meanings","definition","long_name") if a in d[k].attrs}
                   for k in ("target_classification","detection_status","signal_source_status","radar_attenuation_status") if k in d}
            summary=dict(site=row["site"],date=row["date"],uuid=row["uuid"],status="ok",flags=flags,
                         counts={},joint_target_detection={},joint_target_signal={})
            src=d.signal_source_status.transpose("time","height").values if "signal_source_status" in d else None
            for name,mask in [("all_day_all_heights",np.ones(c.shape,bool)),("all_day_low_150_1450m",low),("frozen_windows_gates",use)]:
                summary["counts"][name]=dict(pixels=int(mask.sum()),raw_liquid=int((mask&raw).sum()),
                    quality_liquid=int((mask&good).sum()),source_flag_liquid=int((mask&raw&np.isin(src,[1,3])).sum()) if src is not None else None)
                summary["joint_target_detection"][name]=hist(c,st,mask)
                if src is not None:summary["joint_target_signal"][name]=hist(c,src,mask)
            return summary
def run(prior,out):
    out=pathlib.Path(out);out.mkdir(parents=True,exist_ok=True)
    files=list(pathlib.Path(prior).rglob("ledger.json"))
    if len(files)!=1:raise ValueError("exact pinned reference ledger required")
    source=json.loads(files[0].read_text());selected=[r for r in source if r["status"]=="ok" and r.get("url") and r.get("uuid")]
    rows=[]
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
        tasks={ex.submit(audit,row):row for row in selected}
        for fut in concurrent.futures.as_completed(tasks):
            r=tasks[fut]
            try:q=fut.result()
            except Exception as e:q=dict(site=r["site"],date=r["date"],uuid=r["uuid"],status="failed",error=repr(e),traceback=traceback.format_exc())
            rows.append(q);print(json.dumps({k:v for k,v in q.items() if k not in ("flags","joint_target_detection","joint_target_signal","traceback")}),flush=True)
    (out/"file_audit.json").write_text(json.dumps(rows,indent=2))
    ok=[r for r in rows if r["status"]=="ok"]
    if not ok:raise RuntimeError("no audited reference files")
    sums={};joints={}
    for name in ("all_day_all_heights","all_day_low_150_1450m","frozen_windows_gates"):
        sums[name]={k:sum(r["counts"][name][k] for r in ok if r["counts"][name][k] is not None) for k in ("pixels","raw_liquid","quality_liquid")}
        src=[r["counts"][name]["source_flag_liquid"] for r in ok if r["counts"][name]["source_flag_liquid"] is not None]
        sums[name]["source_flag_liquid"]=sum(src) if src else None
        for typ in ("joint_target_detection","joint_target_signal"):
            a={}
            for r in ok:
                for k,v in r[typ].get(name,{}).items():a[k]=a.get(k,0)+v
            joints[typ+"|"+name]=a
    report=dict(status="raw_source_flag_audit_no_refit",planned=len(selected),successful=len(ok),counts=sums,joint_counts=joints,
        note="If raw liquid absent in frozen windows, sampling support failed; if raw liquid present but QC removes it, investigate actual per-file definitions and signal_source_status. No post hoc positive relabeling.")
    (out/"summary.json").write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))
    if len(ok)<.8*len(selected):raise RuntimeError("insufficient replay coverage")
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--prior",required=True);p.add_argument("--out",required=True);a=p.parse_args();run(a.prior,a.out)
