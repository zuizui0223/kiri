"""Re-extract the frozen V0.14 files using documented signal-source semantics.
Sequential netCDF read; preserve exact time, site, height and file identifiers.
This is a corrected measurement-support diagnostic, not an untouched new test.
"""
import argparse,json,pathlib,tempfile,traceback
import numpy as np
import pandas as pd
import xarray as xr
from scripts.global_visibility import session,get
from scripts.cloudnet_vertical_reference import scalar,HOURS,AGL,SITES
from kiri.cloudnet_labels import nearest_gates
from kiri.cloudnet_signal import signal_reference

def extract(row):
    with tempfile.TemporaryDirectory() as tmp:
        p=pathlib.Path(tmp)/"classification.nc";p.write_bytes(get(session(),row["url"]).content)
        with xr.open_dataset(p) as ds:
            needed={"target_classification","detection_status","signal_source_status","time","height","latitude","longitude","altitude"}
            if not needed<=set(ds.variables):raise ValueError("source lacks separate signal status")
            if ds.height.attrs.get("units") not in ("m","meter","metre") or ds.height.attrs.get("standard_name") not in ("height_above_mean_sea_level","altitude"):raise ValueError("height datum")
            lat,lon,elev=(scalar(ds,k) for k in ("latitude","longitude","altitude"))
            h=np.asarray(ds.height.values,float);t=pd.DatetimeIndex(pd.to_datetime(ds.time.values,utc=True))
            if not t.is_monotonic_increasing or t.has_duplicates:raise ValueError("time grid")
            names=("target_classification","detection_status","signal_source_status")
            c,d,s=[ds[k].transpose("time","height").values for k in names]
            # Persist per-file metadata; if explicit flag values exist they
            # must include the documented source code range 0..3.
            flags={k:{a:str(ds[k].attrs[a]) for a in ("flag_values","flag_meanings","definition","long_name") if a in ds[k].attrs} for k in names}
            if "flag_values" in ds.signal_source_status.attrs:
                codes=np.asarray(ds.signal_source_status.attrs["flag_values"])
                if not set(range(4))<=set(codes.astype(int).ravel()):raise ValueError("unrecognized signal code definitions")
            primary=signal_reference(c,d,s);strict=signal_reference(c,d,s,strict=True)
            gate,supported=nearest_gates(h,elev+AGL)
            rows=[]
            for hour in HOURS:
                stamp=pd.Timestamp(row["date"],tz="UTC")+pd.Timedelta(hours=hour)
                window=(t>=stamp-pd.Timedelta(minutes=15))&(t<stamp+pd.Timedelta(minutes=15))
                n=int(window.sum())
                if n<5:continue
                cadence=np.median(np.diff(t[window].asi8))/1e9
                if not 0<cadence<=120:continue
                for j,a in enumerate(AGL):
                    k=gate[j];v=primary[window,k] if supported[j] else np.full(n,np.nan)
                    u=strict[window,k] if supported[j] else np.full(n,np.nan)
                    rows.append(dict(site=row["site"],split=SITES[row["site"]],slot=stamp.isoformat(),day=row["date"],
                      latitude=lat,longitude=lon,site_altitude_m=elev,requested_agl_m=a,
                      actual_height_msl_m=float(h[k]) if supported[j] else np.nan,
                      time_samples=n,valid=int(np.isfinite(v).sum()),positive=int((v==1).sum()),
                      strict_valid=int(np.isfinite(u).sum()),strict_positive=int((u==1).sum()),
                      gate_supported=bool(supported[j]),source_uuid=row["uuid"]))
    return rows,dict(status="ok",site=row["site"],date=row["date"],uuid=row["uuid"],flags=flags,rows=len(rows),
        positives=sum(x["positive"] for x in rows),strict_positives=sum(x["strict_positive"] for x in rows))
def run(prior,out):
    out=pathlib.Path(out);out.mkdir(parents=True,exist_ok=True)
    p=list(pathlib.Path(prior).rglob("ledger.json"))
    if len(p)!=1:raise ValueError("pinned ledger required")
    source=json.loads(p[0].read_text());selected=[r for r in source if r["status"]=="ok" and r.get("url") and r.get("uuid")]
    rows=[];ledger=[]
    for r in selected:
        try:x,m=extract(r);rows.extend(x)
        except Exception as e:m=dict(status="failed",site=r["site"],date=r["date"],uuid=r["uuid"],error=repr(e),traceback=traceback.format_exc())
        ledger.append(m);(out/"ledger.json").write_text(json.dumps(ledger,indent=2));print(json.dumps({k:v for k,v in m.items() if k not in ("flags","traceback")}),flush=True)
    if not rows:raise RuntimeError("no corrected reference")
    d=pd.DataFrame(rows).sort_values(["site","slot","requested_agl_m"])
    d.to_csv(out/"vertical_reference.csv.gz",index=False)
    groups={}
    for name,n,k in [("primary","valid","positive"),("strict","strict_valid","strict_positive")]:
        q=d[d[n]>=.5*d.time_samples]
        groups[name]=dict(rows=len(q),positive_windows=int((q[k]>0).sum()),
            by_split={s:dict(rows=len(g),positive_windows=int((g[k]>0).sum()),sites=int(g.site.nunique()),days=int(g.day.nunique())) for s,g in q.groupby("split")})
    report=dict(status="corrected_signal_supported_reference_same_panel",planned=len(selected),successful=sum(x["status"]=="ok" for x in ledger),groups=groups)
    (out/"summary.json").write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))
    if report["successful"]<.8*len(selected):raise RuntimeError("insufficient file support")
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--prior",required=True);p.add_argument("--out",required=True);a=p.parse_args();run(a.prior,a.out)
