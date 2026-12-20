"""Public Cloudnet daily classifications, fixed site/date/hour panel.
Observe a column at the instrument; do not extrapolate to the surface.
"""
import argparse,concurrent.futures,json,pathlib,tempfile,traceback
import numpy as np
import pandas as pd
import xarray as xr
from scripts.global_visibility import session,get
from kiri.cloudnet_labels import liquid_reference,nearest_gates

API="https://cloudnet.fmi.fi/api/files"
SITES={"juelich":"train","hyytiala":"train","palaiseau":"train","granada":"cal","ny-alesund":"test","leipzig":"test","mace-head":"test"}
DATES=[f"2024-{m:02d}-01" for m in range(1,13,2)]
HOURS=(3,9,15,21)
AGL=np.arange(150.,1501.,100.)
def scalar(ds,name):
    a=np.asarray(ds[name].values,float)
    a=a[np.isfinite(a)]
    if not len(a) or np.ptp(a)>(2. if name=="altitude" else .01):raise ValueError(f"moving/unknown {name}")
    return float(np.median(a))
def process(site,date):
    s=session();ledger=dict(site=site,date=date,status="failed")
    q=get(s,API,params={"site":site,"date":date,"product":"classification"}).json()
    if not isinstance(q,list):raise ValueError("unexpected API response")
    q=[x for x in q if not x.get("tombstoneReason")]
    if not q:ledger["status"]="no_product";return [],ledger
    if len(q)!=1:raise ValueError(f"ambiguous latest products: {len(q)}")
    f=q[0];url=f["downloadUrl"];ledger.update(uuid=f["uuid"],pid=f.get("pid"),url=url,filename=f["filename"],version=f.get("version"),volatile=f.get("volatile"))
    with tempfile.TemporaryDirectory() as tmp:
        p=pathlib.Path(tmp)/"classification.nc";p.write_bytes(get(s,url).content)
        with xr.open_dataset(p) as ds:
            required={"target_classification","detection_status","time","height","latitude","longitude","altitude"}
            if not required<=set(ds.variables):raise ValueError("classification schema mismatch")
            if ds.height.attrs.get("units") not in ("m","meter","metre"):raise ValueError("height units")
            if ds.height.attrs.get("standard_name") not in ("height_above_mean_sea_level","altitude"):
                raise ValueError(f"height datum not MSL: {ds.height.attrs}")
            lat,lon,elev=(scalar(ds,k) for k in ("latitude","longitude","altitude"))
            height=np.asarray(ds.height.values,float)
            time=pd.DatetimeIndex(pd.to_datetime(ds.time.values,utc=True))
            if not time.is_monotonic_increasing or time.has_duplicates:raise ValueError("time grid")
            c=ds.target_classification.transpose("time","height").values
            d=ds.detection_status.transpose("time","height").values
            lab=liquid_reference(c,d);strict=liquid_reference(c,d,strict=True)
            # Actual gates are retained, not resampled observations. Use only
            # requested heights with a nearby gate inside the measured range.
            gate,supported=nearest_gates(height,elev+AGL)
            rows=[]
            for hour in HOURS:
                t=pd.Timestamp(date,tz="UTC")+pd.Timedelta(hours=hour)
                window=(time>=t-pd.Timedelta(minutes=15))&(time<t+pd.Timedelta(minutes=15))
                n=int(window.sum())
                if n<5:continue
                cadence=np.median(np.diff(time[window].asi8))/1e9
                if not 0<cadence<=120:continue
                for j,a in enumerate(AGL):
                    k=gate[j];v=lab[window,k] if supported[j] else np.full(n,np.nan);u=strict[window,k] if supported[j] else np.full(n,np.nan)
                    rows.append(dict(site=site,split=SITES[site],slot=t.isoformat(),day=date,latitude=lat,longitude=lon,
                      site_altitude_m=elev,requested_agl_m=a,actual_height_msl_m=float(height[k]) if supported[j] else np.nan,
                      time_samples=n,valid=int(np.isfinite(v).sum()),positive=int((v==1).sum()),
                      strict_valid=int(np.isfinite(u).sum()),strict_positive=int((u==1).sum()),
                      source_uuid=f["uuid"],gate_supported=bool(supported[j])))
    ledger.update(status="ok",rows=len(rows),valid_samples=int(sum(r["valid"] for r in rows)),
        positive_samples=int(sum(r["positive"] for r in rows)),site_altitude_m=elev)
    return rows,ledger
def run(out):
    out=pathlib.Path(out);out.mkdir(parents=True,exist_ok=True)
    plan=[(s,d) for s in SITES for d in DATES];ledger=[];rows=[]
    (out/"plan.json").write_text(json.dumps(dict(sites=SITES,dates=DATES,hours=HOURS,requested_agl_m=AGL.tolist()),indent=2))
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
        futures={ex.submit(process,*x):x for x in plan}
        for fut in concurrent.futures.as_completed(futures):
            s,d=futures[fut]
            try:r,l=fut.result();rows.extend(r)
            except Exception as e:l=dict(site=s,date=d,status="failed",error=repr(e),traceback=traceback.format_exc())
            ledger.append(l);print(json.dumps({k:v for k,v in l.items() if k!="traceback"}),flush=True)
    (out/"ledger.json").write_text(json.dumps(ledger,indent=2))
    if not rows:raise RuntimeError("no actual reference observations")
    df=pd.DataFrame(rows).sort_values(["site","slot","requested_agl_m"]);df.to_csv(out/"vertical_reference.csv.gz",index=False)
    q=df[df.valid>=.5*df.time_samples]
    summary=dict(status="observed_cloudnet_classification_support_not_surface_fog",
        planned_files=len(plan),successful_files=sum(x["status"]=="ok" for x in ledger),rows=len(df),
        sufficiently_supported_rows=len(q),sites=int(q.site.nunique()),
        by_site={s:dict(rows=len(g),valid=int(g.valid.sum()),positive=int(g.positive.sum()),
            days=int(g.day.nunique())) for s,g in q.groupby("site")})
    (out/"summary.json").write_text(json.dumps(summary,indent=2));print(json.dumps(summary,indent=2))
    if q.site.nunique()<3:raise RuntimeError("insufficient site reference support")
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--out",required=True);run(p.parse_args().out)
