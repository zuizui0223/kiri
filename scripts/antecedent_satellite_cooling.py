"""V0.36: prior-night GOES C13 brightness-temperature contrasts versus measured air cooling.
Outcome-conditioned 2021 mechanism audit, NOT a new fog probability validation.
"""
import argparse,hashlib,json,pathlib,re,tempfile,traceback
import xml.etree.ElementTree as ET
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from kiri.satellite_metrics import solar_elevation
from scripts.satellite_subgrid_audit import bootstrap_means
from scripts.global_visibility import session,get
BASE="https://noaa-goes16.s3.amazonaws.com"

CAP=96
LAGS=(1,3)
KEYS=["pair_id","event_slot"]
UPGRADE=pd.Timestamp("2021-11-29T19:00:00Z")
def hashkey(x):
    return hashlib.sha256(("kiri-v036:"+str(x)).encode()).hexdigest()
def make_plan(parent,out):
    out=pathlib.Path(out);out.mkdir(parents=True,exist_ok=True)
    d=pd.read_csv(parent,dtype={"pair_id":str})
    d["slot"]=pd.to_datetime(d.slot,utc=True,errors="raise")
    if len(d)!=2656 or d.duplicated(["pair_id","slot"]).any() or not d.slot.dt.year.eq(2021).all():raise ValueError("wrong pinned V0.34 parent")
    q=d[d.illumination.eq("night")&d.lag1_both_clear.eq(True)&d.lag3_both_clear.eq(True)].dropna(subset=["change_t_K","change_td_K","change_depression_K"]).copy()
    if len(q)!=604:raise ValueError("wrong two-lag night support")
    # Both antecedent observations must be nocturnal at both stations.
    ok=np.ones(len(q),bool)
    for lag in LAGS:
        for side in ("a","b"):
            zen=[solar_elevation(t-pd.Timedelta(hours=lag),x,y) for t,x,y in zip(q.slot,q["LONGITUDE_"+side],q["LATITUDE_"+side])]
            ok &= np.asarray(zen)<=-5
    q=q[ok].copy()
    q["event_slot"]=q.slot
    q["month"]=q.slot.dt.month
    q["rank"]=[hashkey(f"{a}:{b.isoformat()}") for a,b in zip(q.pair_id,q.slot)]
    # Choose independently of temperature contrast, cloud state and satellite quality.
    q=q.sort_values("rank").groupby(["pair_id","day"]).head(1)
    q=q.sort_values("rank").groupby(["pair_id","month"]).head(3)
    times=sorted(q.slot.unique(),key=lambda x:hashkey("event:"+pd.Timestamp(x).isoformat()))[:CAP]
    q=q[q.slot.isin(times)].sort_values(KEYS).copy()
    if not len(q):raise RuntimeError("no nominal nocturnal events")
    rows=[]
    for r in q.itertuples(index=False):
        aa,bb=r.pair_id.split(":")
        for side,station in (("a",aa),("b",bb)):
            for lag in LAGS:
                t=r.event_slot-pd.Timedelta(hours=lag)
                obs=pd.Timestamp(getattr(r,f"time_{side}_lag{lag}"))
                rows.append(dict(pair_id=r.pair_id,event_slot=r.event_slot,side=side,lag=lag,STATION=station,
                    slot=t,time=obs,LONGITUDE=getattr(r,"LONGITUDE_"+side),LATITUDE=getattr(r,"LATITUDE_"+side)))
    planned=pd.DataFrame(rows)
    if planned.duplicated(KEYS+["side","lag"]).any():raise ValueError("duplicate request")
    q.to_csv(out/"events.csv.gz",index=False)
    planned.to_csv(out/"requests.csv.gz",index=False)
    report=dict(status="frozen_antecedent_scan_plan",parent_night_events=604,eligible_nominal_night=int(ok.sum()),
        selected_events=len(q),distinct_pairs=int(q.pair_id.nunique()),days=int(q.day.nunique()),
        event_times=int(q.slot.nunique()),antecedent_scan_times=int(planned.slot.nunique()))
    (out/"summary.json").write_text(json.dumps(report,indent=2));print(json.dumps(report))

def c13_stamps(key):
    """Exact operational GOES-16 CONUS C13 product filename."""
    return re.fullmatch(r"OR_ABI-L2-CMIPC-M\d+C13_G16_s(\d{13,})_e(\d{13,})_c\d+\.nc",pathlib.PurePosixPath(key).name)

def list_c13(s,slot):
    """Single-band archive retrieval; filter C13 before selecting nearest scan."""
    from scripts.goes_station_top import parse_stamp
    product="ABI-L2-CMIPC";candidates=[]
    for hour in (slot.floor("h")-pd.Timedelta(hours=1),slot.floor("h")):
        prefix=f"{product}/{hour.year}/{hour.dayofyear:03d}/{hour.hour:02d}/"
        token=None
        for _ in range(10):
            params={"list-type":"2","prefix":prefix,"max-keys":"1000"}
            if token:params["continuation-token"]=token
            root=ET.fromstring(get(s,BASE,params=params).content)
            for el in root.findall(".//{*}Key"):
                key=el.text or ""
                m=c13_stamps(key)
                if not m:continue
                a,b=map(parse_stamp,m.groups());mid=a+(b-a)/2
                delta=abs((mid-slot).total_seconds())
                if delta<=600 and 0<(b-a).total_seconds()<900:candidates.append((delta,key,a,b,mid))
            token=root.findtext(".//{*}NextContinuationToken")
            if not token:break
        else:raise RuntimeError("CMIPC inventory truncated")
    if not candidates:return None
    _,key,a,b,mid=min(candidates,key=lambda x:(x[0],x[1]))
    return dict(key=key,start=a.isoformat(),end=b.isoformat(),mid=mid.isoformat())

def read_pixel(s,record,q,kind):
    import xarray as xr
    from kiri.geos_grid import ground_scan,nearest_axis
    from scripts.goes_station_top import scalar_attrs
    with tempfile.TemporaryDirectory() as temp:
        p=pathlib.Path(temp)/"scan.nc"
        with get(s,BASE+"/"+record["key"],stream=True) as rr,p.open("wb") as f:
            for chunk in rr.iter_content(1024*1024):
                if chunk:f.write(chunk)
        with xr.open_dataset(p,decode_times=False) as d:
            attrs=scalar_attrs(d)
            if d.x.attrs.get("units") not in ("rad","radian","radians") or d.y.attrs.get("units") not in ("rad","radian","radians"):raise ValueError("unexpected scan units")
            x,y,view,seen=ground_scan(q.LONGITUDE,q.LATITUDE,attrs)
            ix,ox,dx=nearest_axis(d.x.values,x);iy,oy,dy=nearest_axis(d.y.values,y)
            spacing=dx*attrs["perspective_point_height"]
            if not 1900<=spacing<=2100 or not 1900<=dy*attrs["perspective_point_height"]<=2100:raise ValueError("unexpected 2km grid")
            ok=seen&ox&oy
            def pick(k):
                v=d[k]
                if v.dims!=("y","x"):raise ValueError("unexpected dimensions "+k)
                a=np.full(len(q),np.nan)
                if ok.any():a[ok]=v.isel(x=xr.DataArray(ix[ok],dims="point"),y=xr.DataArray(iy[ok],dims="point")).values
                return a
            def flags(k):
                vals=np.asarray(d[k].attrs.get("flag_values",[])).ravel()
                names=str(d[k].attrs.get("flag_meanings","")).lower().split()
                if not len(vals) or len(vals)!=len(names):raise ValueError("unverified flag metadata "+k)
                return {int(a):b for a,b in zip(vals,names)}
            dq=flags("DQF")
            if "good" not in dq.get(0,""):raise ValueError("DQF zero not verified good")
            v=pick("DQF");good=ok&np.isfinite(v)&(v==0)
            if kind=="thermal":
                if d.CMI.attrs.get("units") not in ("K","kelvin"):raise ValueError("CMI temperature units")
                value=pick("CMI");valid=good&np.isfinite(value)&(value>=150)&(value<=400)
            elif kind=="mask":
                m=flags("BCM")
                if "clear" not in m.get(0,"") or "cloudy" not in m.get(1,""):raise ValueError("unverified BCM meanings "+str(m))
                value=pick("BCM");valid=good&np.isin(value,[0,1])
            else:raise ValueError("unknown retrieval")
            return dict(value=np.where(valid,value,np.nan),dqf=v,x=np.where(ok,ix,-1),y=np.where(ok,iy,-1),view=view,
                native_x=np.where(ok,d.x.values[ix],np.nan),native_y=np.where(ok,d.y.values[iy],np.nan)),dict(spacing_m=spacing,dqf=dq,good=int(valid.sum()),product=record)

def collocate(requests,out,shard,nshards=4):
    from scripts.goes_station_top import list_scan
    out=pathlib.Path(out);out.mkdir(parents=True,exist_ok=True)
    d=pd.read_csv(requests,dtype={"STATION":str,"pair_id":str})
    for k in ("slot","time","event_slot"):d[k]=pd.to_datetime(d[k],utc=True,errors="raise")
    if d.duplicated(KEYS+["side","lag"]).any():raise ValueError("duplicate requests")
    slots=sorted(d.slot.unique())[shard::nshards]
    rows=[];ledger=[]
    for ts in slots:
        t=pd.Timestamp(ts);q=d[d.slot.eq(t)].copy().reset_index(drop=True)
        r=dict(slot=t.isoformat(),n=len(q),status="failed")
        try:
            with session() as s:
                rec=list_c13(s,t)
                if not rec:raise ValueError("C13 unavailable")
                mask=list_scan(s,"ABI-L2-ACMC",t,pd.Timestamp(rec["start"]))
                if not mask:raise ValueError("co-scan BCM unavailable")
                a,ma=read_pixel(s,rec,q,"thermal");b,mb=read_pixel(s,mask,q,"mask")
            # Verify actual scan-angle match, not assumed pixel alignment.
            joint=(a["x"]>=0)&(b["x"]>=0)&np.isclose(a["native_x"],b["native_x"],atol=1e-7,rtol=0)&np.isclose(a["native_y"],b["native_y"],atol=1e-7,rtol=0)
            mid=pd.Timestamp(rec["mid"]);mmid=pd.Timestamp(mask["mid"])
            if abs((mid-mmid).total_seconds())>120:raise ValueError("co-scan midpoint mismatch")
            q["bt13_K"]=a["value"];q["bcm"]=np.where(joint,b["value"],np.nan)
            q["sat_x"]=a["x"];q["sat_y"]=a["y"];q["view_zenith_deg"]=a["view"]
            q["scan_mid"]=mid.isoformat();q["scan_key"]=rec["key"];q["mask_key"]=mask["key"]
            q["obs_scan_delta_min"]=(q.time-mid).abs().dt.total_seconds()/60
            q["scan_night"]=solar_elevation(mid,q.LONGITUDE,q.LATITUDE)<=-5
            q["mask_era"]=np.where(mid>=UPGRADE,"enterprise","baseline")
            rows.append(q)
            r.update(status="ok",thermal=ma,mask=mb,joint_grid_rows=int(joint.sum()),
                     clear_rows=int((q.bcm==0).sum()))
        except Exception as exc:r.update(error=repr(exc),traceback=traceback.format_exc())
        ledger.append(r);(out/"ledger.json").write_text(json.dumps(ledger,indent=2));print(json.dumps({k:v for k,v in r.items() if k!="traceback"}),flush=True)
    if not rows:raise RuntimeError("no prior satellite scans")
    pd.concat(rows,ignore_index=True).to_csv(out/"antecedent_satellite.csv.gz",index=False)
    if sum(x["status"]=="ok" for x in ledger)<.8*len(slots):raise RuntimeError("insufficient paired thermal/mask acquisition")

def compare(q,key,truth):
    a=q.dropna(subset=[key,truth]).copy()
    if not len(a):return {"events":0}
    x=a[key].to_numpy();y=a[truth].to_numpy()
    a["score"]=np.where(x<0,1.,np.where(x==0,.5,0.))
    # Same-sign score gives half credit for one tie, not both.
    a["agreement"]=np.where((x==0)|(y==0),.5,(np.sign(x)==np.sign(y)).astype(float))
    a["gain"]=a.score-.5
    g=a.groupby(["pair_id","block"],as_index=False).agg(score=("score","mean"),agreement=("agreement","mean"))
    g["gain"]=g.score-.5
    rho=spearmanr(x,y).statistic if len(a)>2 and np.ptp(x)>0 and np.ptp(y)>0 else np.nan
    return dict(events=len(a),pairs=int(a.pair_id.nunique()),days=int(a.day.nunique()),blocks=int(a.block.nunique()),
        observed_air_lower_concordance=float(np.where(y<0,1.,np.where(y==0,.5,0.)).mean()),
        satellite_lower_concordance_equal_pair=float(g.score.mean()),satellite_lower_concordance_event=float(a.score.mean()),
        sign_agreement_equal_pair=float(g.agreement.mean()),spearman=float(rho) if np.isfinite(rho) else None,
        mean_absolute_contrast_difference_K=float(abs(x-y).mean()),
        pair_weighted_block_gain=bootstrap_means(g,"gain","block"),
        event_weighted_day_gain=bootstrap_means(a,"gain","day"))

def audit(plan,root,out):
    out=pathlib.Path(out);out.mkdir(parents=True,exist_ok=True)
    q=pd.read_csv(pathlib.Path(plan)/"events.csv.gz",dtype={"pair_id":str})
    q["event_slot"]=pd.to_datetime(q.event_slot,utc=True,errors="raise")
    paths=sorted(pathlib.Path(root).rglob("antecedent_satellite.csv.gz"))
    if len(paths)!=4:raise ValueError("four actual shards required")
    a=pd.concat([pd.read_csv(p,dtype={"pair_id":str,"STATION":str}) for p in paths],ignore_index=True)
    a["event_slot"]=pd.to_datetime(a.event_slot,utc=True,errors="raise")
    if a.duplicated(KEYS+["side","lag"]).any():raise ValueError("duplicate scan keys")
    for side in ("a","b"):
        for lag in LAGS:
            v=a[a.side.eq(side)&a.lag.eq(lag)].copy()
            v["valid"]=v.bt13_K.notna()&v.bcm.notna()&v.scan_night.eq(True)&v.obs_scan_delta_min.le(30)
            fields=["bt13_K","bcm","sat_x","sat_y","scan_mid","scan_key","mask_era","valid"]
            v=v[KEYS+fields].rename(columns={x:f"{x}_{side}{lag}" for x in fields})
            q=q.merge(v,on=KEYS,how="left",validate="one_to_one")
    tags=[s+str(l) for s in ("a","b") for l in LAGS]
    current_times=pd.concat([pd.to_datetime(q["time_"+s],utc=True,errors="raise") for s in ("a","b")],axis=1)
    q["valid_all"]=np.logical_and.reduce([q["valid_"+s].eq(True) for s in tags])
    for lag in LAGS:
        q["valid_all"] &= q[f"scan_key_a{lag}"].eq(q[f"scan_key_b{lag}"])
        earlier=pd.to_datetime(q[f"scan_mid_a{lag}"],utc=True,errors="coerce")
        q["valid_all"] &= earlier.lt(current_times.min(axis=1))
        q["valid_all"] &= (q[f"sat_x_a{lag}"].ne(q[f"sat_x_b{lag}"])|q[f"sat_y_a{lag}"].ne(q[f"sat_y_b{lag}"]))
    # Same physical ground-projected pixel for each station at the two antecedent times.
    for s in ("a","b"):
        q["valid_all"] &= q[f"sat_x_{s}1"].eq(q[f"sat_x_{s}3"])&q[f"sat_y_{s}1"].eq(q[f"sat_y_{s}3"])
    q["all_bcm_clear"]=np.logical_and.reduce([q["bcm_"+s].eq(0) for s in tags])
    def orient(x,y):return np.where(q.fog_a.eq(1),x-y,y-x)
    q["prior_bt_contrast_K"]=orient(q.bt13_K_a1,q.bt13_K_b1)
    q["bt_cooling_contrast_K"]=orient(q.bt13_K_a1-q.bt13_K_a3,q.bt13_K_b1-q.bt13_K_b3)
    z=q[q.valid_all].copy();clear=z[z.all_bcm_clear].copy()
    report=dict(status="antecedent_satellite_air_cooling_association_not_fog_probability",
       planned_events=len(q),supported_events=len(z),all_four_clear_events=len(clear),groups={})
    for name,g in [("all_valid",z),("all_four_BCM_clear_or_probably_clear",clear),
        ("cloud_at_one_or_more_antecedent_endpoints",z[~z.all_bcm_clear]),
        ("clear_heldout_blocks",clear[clear.heldout_block.eq(True)]),
        ("clear_baseline_mask",clear[clear.mask_era_a1.eq("baseline")&clear.mask_era_a3.eq("baseline")]),
        ("clear_enterprise_mask",clear[clear.mask_era_a1.eq("enterprise")&clear.mask_era_a3.eq("enterprise")])]:
        report["groups"][name]={"lag1":compare(g,"prior_bt_contrast_K","lag1_t_K"),
                               "lag3_to_lag1":compare(g,"bt_cooling_contrast_K","change_t_K"),
                               "passes_descriptive_support":len(g)>=30 and g.pair_id.nunique()>=10 and g.day.nunique()>=10}
    report["warning"]="Exploratory reuse of 2021 cases, not independent fog prediction. BCM zero is clear or probably clear, not perfect cloud-free truth. C13 TOA brightness temperature is not 2m air temperature or retrieved LST. Ground-projected 2km pixels, parallax/emissivity/land-cover/atmospheric differences remain. No calibration, annual hours or fine-resolution product. Day/block intervals separate; correlations descriptive."
    q.to_csv(out/"matched_events.csv.gz",index=False)
    (out/"summary.json").write_text(json.dumps(report,indent=2,allow_nan=False));print(json.dumps(report,allow_nan=False))

if __name__=="__main__":
    p=argparse.ArgumentParser();sub=p.add_subparsers(dest="mode",required=True)
    a=sub.add_parser("plan");a.add_argument("--parent",required=True);a.add_argument("--out",required=True)
    b=sub.add_parser("pairs");b.add_argument("--requests",required=True);b.add_argument("--out",required=True);b.add_argument("--shard",required=True,type=int)
    c=sub.add_parser("audit");c.add_argument("--plan",required=True);c.add_argument("--root",required=True);c.add_argument("--out",required=True)
    a=p.parse_args()
    if a.mode=="plan":make_plan(a.parent,a.out)
    elif a.mode=="pairs":collocate(a.requests,a.out,a.shard)
    else:audit(a.plan,a.root,a.out)
