"""Real NOAA GOES-16 cloud top / phase collocations on frozen 2023 station panel.
Upper cloud-top presence is a retrieval, not measured opacity or fog absence.
Use original product grids, ground-projected nearest pixel, no parallax correction.
"""
import argparse,datetime as dt,json,pathlib,re,tempfile,traceback
import xml.etree.ElementTree as ET
import numpy as np
import pandas as pd
import xarray as xr
from kiri.geos_grid import ground_scan,nearest_axis
from scripts.global_visibility import session,get
BASE="https://noaa-goes16.s3.amazonaws.com"
PRODUCTS={"height10":"ABI-L2-ACHAF","phase2":"ABI-L2-ACTPF","height2":"ABI-L2-ACHA2KMF"}
# A conservative prescreen only, before labels or retrieval results are inspected.
REGION=dict(lon_min=-150.,lon_max=0.,lat_min=-65.,lat_max=65.)
def parse_stamp(s):
    # YYYY + day-of-year + hhmmss + fractional seconds (usually tenths).
    if len(s)<13:raise ValueError("scan stamp")
    t=dt.datetime.strptime(s[:13],"%Y%j%H%M%S").replace(tzinfo=dt.timezone.utc)
    if len(s)>13:t+=dt.timedelta(seconds=float("0."+s[13:]))
    return pd.Timestamp(t)
def list_scan(s,product,slot,anchor=None):
    candidates=[]
    for hour in (slot.floor("h")-pd.Timedelta(hours=1),slot.floor("h")):
        prefix=f"{product}/{hour.year}/{hour.dayofyear:03d}/{hour.hour:02d}/"
        r=ET.fromstring(get(s,BASE,params={"list-type":"2","prefix":prefix,"max-keys":"1000"}).content)
        if r.findtext(".//{*}IsTruncated")=="true":raise ValueError("truncated hourly inventory")
        for key in r.findall(".//{*}Key"):
            k=key.text or ""
            m=re.search(r"_s(\d{13,})_e(\d{13,})_c\d+\.nc$",k)
            if not m:continue
            start,end=map(parse_stamp,m.groups());mid=start+(end-start)/2
            distance=abs((start-anchor).total_seconds()) if anchor is not None else abs((mid-slot).total_seconds())
            if distance<=(60 if anchor is not None else 600) and 0<(end-start).total_seconds()<900:
                candidates.append((distance,k,start,end,mid))
    if not candidates:return None
    _,key,start,end,mid=min(candidates,key=lambda a:(a[0],a[1]))
    return dict(key=key,start=start.isoformat(),end=end.isoformat(),mid=mid.isoformat())
def scalar_attrs(d):
    if "goes_imager_projection" not in d:raise ValueError("missing projection")
    return dict(d.goes_imager_projection.attrs)
def sample(s,record,kind,q):
    with tempfile.TemporaryDirectory() as tmp:
        path=pathlib.Path(tmp)/"scan.nc";r=get(s,BASE+"/"+record["key"]);path.write_bytes(r.content)
        with xr.open_dataset(path,decode_times=False) as d:
            var="Phase" if kind=="phase2" else "HT"
            if not {var,"DQF","x","y","goes_imager_projection"}<=set(d.variables):raise ValueError("unexpected product schema")
            if d[var].dims!=("y","x") or d.DQF.dims!=("y","x"):raise ValueError("unexpected grid dims")
            if d.x.attrs.get("units") not in ("rad","radian","radians") or d.y.attrs.get("units") not in ("rad","radian","radians"):raise ValueError("scan angle units")
            if var=="HT" and d[var].attrs.get("units") not in ("m","meter","meters"):raise ValueError("height units")
            attrs=scalar_attrs(d)
            x,y,zen,seen=ground_scan(q.LONGITUDE,q.LATITUDE,attrs)
            ix,ox,dx=nearest_axis(d.x.values,x);iy,oy,dy=nearest_axis(d.y.values,y)
            ok=seen&ox&oy
            # Vectorized indexing retains original product support, not upsampled data.
            def pick(v):
                a=np.full(len(q),np.nan)
                if ok.any():
                    a[ok]=d[v].isel(x=xr.DataArray(ix[ok],dims="point"),y=xr.DataArray(iy[ok],dims="point")).values
                return a
            val,flag=pick(var),pick("DQF")
            info=dict(variable=var,units=d[var].attrs.get("units"),
                flag_values=str(d[var].attrs.get("flag_values","")),flag_meanings=str(d[var].attrs.get("flag_meanings","")),
                dqf_values=str(d.DQF.attrs.get("flag_values","")),dqf_meanings=str(d.DQF.attrs.get("flag_meanings","")),
                shape=[d.sizes["y"],d.sizes["x"]],native_nadir_grid_m=float(dx*attrs["perspective_point_height"]),
                file_bytes=path.stat().st_size,record=record)
            # Accept only documented good quality code 0; report raw codes as well.
            if "good" not in info["dqf_meanings"].lower():raise ValueError("unrecognized DQF meanings")
            flags=np.asarray(d.DQF.attrs.get("flag_values",[])).ravel()
            meanings=info["dqf_meanings"].split()
            if not len(flags) or len(flags)!=len(meanings) or not any(int(a)==0 and "good" in b.lower() for a,b in zip(flags,meanings)):
                raise ValueError("DQF zero not verified good")
            good=ok&np.isfinite(val)&(flag==0)
            if var=="HT":good &= (val>=-1000)&(val<=30000)
            else:
                # Verify code metadata before interpreting phase.
                vf=np.asarray(d[var].attrs.get("flag_values",[])).ravel()
                vm=info["flag_meanings"].lower().split()
                if len(vf)!=len(vm) or not len(vf):raise ValueError("phase code metadata")
                mapping={int(a):b for a,b in zip(vf,vm)}
                if not ("clear" in mapping.get(0,"") and ("water" in mapping.get(1,"") or "liquid" in mapping.get(1,"")) and "super" in mapping.get(2,"") and "mixed" in mapping.get(3,"") and "ice" in mapping.get(4,"")):
                    raise ValueError("unrecognized phase mapping "+str(mapping))
                good &= np.isin(val,[0,1,2,3,4])
            return dict(raw=val,dqf=flag,value=np.where(good,val,np.nan),zen=zen,seen=ok,ix=np.where(ok,ix,-1),iy=np.where(ok,iy,-1)),info
def run(csv,out,shard,nshards):
    out=pathlib.Path(out);out.mkdir(parents=True,exist_ok=True)
    d=pd.read_csv(csv,dtype={"STATION":str});d["slot"]=pd.to_datetime(d.slot,utc=True,errors="raise")
    if d.duplicated(["STATION","slot"]).any() or not d.slot.dt.year.eq(2023).all():raise ValueError("wrong pinned panel")
    d=d[d.fog.isin([0,1])&d.LONGITUDE.between(REGION["lon_min"],REGION["lon_max"])&d.LATITUDE.between(REGION["lat_min"],REGION["lat_max"])].copy()
    slots=sorted(d.slot.unique())[shard::nshards];rows=[];ledger=[]
    for ts in slots:
        t=pd.Timestamp(ts);q=d[d.slot==t].copy().reset_index(drop=True)
        rec=dict(slot=t.isoformat(),rows=len(q),status="failed",products={})
        s=session()
        try:
            f=list_scan(s,PRODUCTS["height10"],t)
            if not f:raise ValueError("height scan unavailable")
            anchor=pd.Timestamp(f["start"])
            products={"height10":f,"phase2":list_scan(s,PRODUCTS["phase2"],t,anchor)}
            if not products["phase2"]:raise ValueError("co-scan phase unavailable")
            # Newer 2km height product is optional, never mixed into baseline.
            if t>=pd.Timestamp("2023-03-24",tz="UTC"):
                try:products["height2"]=list_scan(s,PRODUCTS["height2"],t,anchor)
                except Exception as e:rec["products"]["height2"]={"error":repr(e)}
            for kind,scan in products.items():
                if scan is None:continue
                try:
                    v,info=sample(s,scan,kind,q);rec["products"][kind]=info
                    for name,a in v.items():q[kind+"_"+name]=a
                    q[kind+"_source_key"]=scan["key"]
                except Exception as e:
                    rec["products"][kind]={"error":repr(e),"record":scan}
                    if kind!="height2":raise
            rows.append(q);rec.update(status="ok",seen=int((q.height10_seen&q.phase2_seen).sum()),
                good_height=int(q.height10_value.notna().sum()),good_phase=int(q.phase2_value.notna().sum()),
                fog=int((q.fog==1).sum()))
        except Exception as e:rec.update(error=repr(e),traceback=traceback.format_exc())
        ledger.append(rec);(out/"ledger.json").write_text(json.dumps(ledger,indent=2));print(json.dumps({k:v for k,v in rec.items() if k not in ("products","traceback")}),flush=True)
    if not rows:raise RuntimeError("no actual satellite pairs")
    d=pd.concat(rows,ignore_index=True);d.to_csv(out/"goes_station_pairs.csv.gz",index=False)
    report=dict(status="actual_goes_top_retrieval_pairs",shard=shard,planned=len(slots),successful=sum(x["status"]=="ok" for x in ledger),rows=len(d),
        both_in_view=int((d.height10_seen&d.phase2_seen).sum()),good_height=int(d.height10_value.notna().sum()),good_phase=int(d.phase2_value.notna().sum()))
    (out/"summary.json").write_text(json.dumps(report,indent=2));print(json.dumps(report))
    if report["successful"]<.8*len(slots):raise RuntimeError("insufficient scan acquisition")
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("csv");p.add_argument("--out",required=True);p.add_argument("--shard",type=int,required=True);p.add_argument("--nshards",type=int,default=4);a=p.parse_args()
    if not 0<=a.shard<a.nshards:raise ValueError("shard")
    run(a.csv,a.out,a.shard,a.nshards)
