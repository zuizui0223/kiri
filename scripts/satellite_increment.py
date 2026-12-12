"""GOES regional 2 km imagery / ERA5 / independent-year station fog comparison.
No local fog map or observed optical obscuration inferred from these point matches.
"""
import argparse,json,pathlib,tempfile,traceback
import numpy as np
import pandas as pd
import xarray as xr
from scipy.special import logit
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from scripts.goes_station_top import BASE,list_scan,scalar_attrs
from scripts.global_visibility import session,get
from kiri.geos_grid import ground_scan,nearest_axis
from kiri.profile_features import THERMO,COVER,LIQUID
from scripts.surface_route_benchmark import R
from scripts.external_profile_benchmark import counts,enough,paired_delta
from scripts.weather_calibrate import metrics
from scripts.satellite_station_panel import heldout

PRODUCT="ABI-L2-MCMIPC"
REFLECT=[2,4,5,6]
THERMAL=[7,13,15]
GEOM=["solar_elevation_deg","view_zenith_deg"]
T=["bt13_K","bt13_minus07_K","bt13_minus15_K"]
D=["r02","r04","r05","r06","r02_minus05","r02_minus06"]
WEATHER=R+THERMO+COVER+LIQUID+GEOM
REQUIRED=R+THERMO[:3]+[COVER[0]]
def solar_elevation(slot,lon,lat):
    # Approximate astronomical illumination, not measured radiation.
    g=2*np.pi/365*(slot.dayofyear-1+(slot.hour+slot.minute/60-12)/24)
    eq=229.18*(.000075+.001868*np.cos(g)-.032077*np.sin(g)-.014615*np.cos(2*g)-.040849*np.sin(2*g))
    dec=.006918-.399912*np.cos(g)+.070257*np.sin(g)-.006758*np.cos(2*g)+.000907*np.sin(2*g)-.002697*np.cos(3*g)+.00148*np.sin(3*g)
    ha=np.deg2rad((slot.hour*60+slot.minute+slot.second/60+eq+4*np.asarray(lon))/4-180)
    p=np.deg2rad(np.asarray(lat))
    return np.rad2deg(np.arcsin(np.clip(np.sin(p)*np.sin(dec)+np.cos(p)*np.cos(dec)*np.cos(ha),-1,1)))
def sample(s,record,q):
    with tempfile.TemporaryDirectory() as tmp:
        file=pathlib.Path(tmp)/"scan.nc"
        # Stream the multiband file; no simultaneous full-scan memory copy.
        with get(s,BASE+"/"+record["key"],stream=True) as response, file.open("wb") as f:
            for chunk in response.iter_content(1024*1024):
                if chunk:f.write(chunk)
        with xr.open_dataset(file,decode_times=False) as d:
            attrs=scalar_attrs(d)
            x,y,zen,seen=ground_scan(q.LONGITUDE,q.LATITUDE,attrs)
            ix,ox,dx=nearest_axis(d.x.values,x);iy,oy,dy=nearest_axis(d.y.values,y)
            if not (1900<=dx*attrs["perspective_point_height"]<=2100 and 1900<=dy*attrs["perspective_point_height"]<=2100):raise ValueError("unexpected MCMIP grid spacing")
            for v in ("x","y"):
                if d[v].attrs.get("units") not in ("rad","radian","radians"):raise ValueError("scan angle units")
            ok=seen&ox&oy
            mid=pd.Timestamp(record["mid"])
            q=q.copy()
            q["view_zenith_deg"]=zen;q["solar_elevation_deg"]=solar_elevation(mid,q.LONGITUDE,q.LATITUDE)
            q["sat_seen"]=ok;q["sat_x"]=np.where(ok,ix,-1);q["sat_y"]=np.where(ok,iy,-1)
            q["scan_key"]=record["key"];q["scan_mid"]=mid.isoformat()
            q["obs_scan_delta_min"]=(pd.to_datetime(q.time,utc=True)-mid).abs().dt.total_seconds()/60
            def pick(name):
                v=d[name]
                if v.dims!=("y","x"):raise ValueError("unexpected band grid "+name)
                a=np.full(len(q),np.nan)
                if ok.any():a[ok]=v.isel(x=xr.DataArray(ix[ok],dims="point"),y=xr.DataArray(iy[ok],dims="point")).values
                return a
            metadata={}
            for b in REFLECT+THERMAL:
                k=f"C{b:02d}";c="CMI_"+k;f="DQF_"+k
                flags=np.asarray(d[f].attrs.get("flag_values",[])).ravel()
                meanings=str(d[f].attrs.get("flag_meanings","")).split()
                if len(flags)!=len(meanings) or not any(int(a)==0 and "good" in z.lower() for a,z in zip(flags,meanings)):
                    raise ValueError("DQF good code not verified "+k)
                unit=d[c].attrs.get("units")
                if unit not in (("1","dimensionless") if b in REFLECT else ("K","kelvin")):raise ValueError("unexpected CMI units "+k+":"+str(unit))
                val,dqf=pick(c),pick(f)
                good=ok&np.isfinite(val)&(dqf==0)
                good &= (val>=0)&(val<=2) if b in REFLECT else (val>=150)&(val<=450)
                q["cmi_"+k]=np.where(good,val,np.nan);q["dqf_"+k]=dqf
                metadata[k]=dict(units=unit,good_pixels=int(good.sum()))
    q["bt13_K"]=q.cmi_C13
    q["bt13_minus07_K"]=q.cmi_C13-q.cmi_C07
    q["bt13_minus15_K"]=q.cmi_C13-q.cmi_C15
    for b in REFLECT:q[f"r{b:02d}"]=q[f"cmi_C{b:02d}"]
    q["r02_minus05"]=q.r02-q.r05;q["r02_minus06"]=q.r02-q.r06
    return q,metadata
def collocate(csv,out,shard,nshards):
    out=pathlib.Path(out);out.mkdir(parents=True,exist_ok=True)
    d=pd.read_csv(csv,dtype={"STATION":str});d["slot"]=pd.to_datetime(d.slot,utc=True)
    if d.duplicated(["STATION","slot"]).any():raise ValueError("duplicate station/time")
    slots=sorted(d.slot.unique())[shard::nshards];rows=[];ledger=[]
    for ts in slots:
        t=pd.Timestamp(ts);q=d[d.slot.eq(t)].copy().reset_index(drop=True)
        r=dict(slot=t.isoformat(),n=len(q),status="failed")
        try:
            with session() as s:
                rec=list_scan(s,PRODUCT,t)
                if not rec:raise ValueError("MCMIPC scan unavailable")
                q,meta=sample(s,rec,q)
            rows.append(q);r.update(status="ok",record=rec,bands=meta,seen=int(q.sat_seen.sum()))
        except Exception as exc:r.update(error=repr(exc),traceback=traceback.format_exc())
        ledger.append(r);(out/"ledger.json").write_text(json.dumps(ledger,indent=2));print(json.dumps({k:v for k,v in r.items() if k!="traceback"}),flush=True)
    if not rows:raise RuntimeError("no imagery matches")
    pd.concat(rows,ignore_index=True).to_csv(out/"satellite_pairs.csv.gz",index=False)
    if sum(r["status"]=="ok" for r in ledger)<.8*len(slots):raise RuntimeError("insufficient satellite acquisition")
def merge_pairs(surface,root):
    q=pd.read_csv(surface,dtype={"STATION":str});q["slot"]=pd.to_datetime(q.slot,utc=True)
    paths=sorted(pathlib.Path(root).rglob("satellite_pairs.csv.gz"))
    if len(paths)!=4:raise ValueError("four satellite shards required")
    a=pd.concat([pd.read_csv(p,dtype={"STATION":str}) for p in paths],ignore_index=True)
    a["slot"]=pd.to_datetime(a.slot,utc=True)
    keys=["STATION","slot"]
    if q.duplicated(keys).any() or a.duplicated(keys).any():raise ValueError("duplicate matching keys")
    keep=keys+["fog","sat_seen","sat_x","sat_y","scan_key","scan_mid","obs_scan_delta_min"]+GEOM+T+D
    d=q.merge(a[keep],on=keys,how="left",validate="one_to_one",suffixes=("","_sat"))
    matched=d.fog_sat.notna()
    if not d.loc[matched,"fog"].eq(d.loc[matched,"fog_sat"]).all():raise ValueError("satellite parent label mismatch")
    return d
def concordance(d,features):
    # Each mixed-label native ERA5 column/time contributes one equally weighted AUC.
    out=[]
    for _,g in d.groupby(["slot","era5_native_lat","era5_native_lon"]):
        if g.fog.nunique()!=2:continue
        out.append({f:float(roc_auc_score(g.fog,g[f])) for f in features})
    return dict(mixed_column_times=len(out),mean_auc={f:float(np.mean([r[f] for r in out])) for f in features} if out else {})
def bench(train,test,sat_train,sat_test,out):
    out=pathlib.Path(out);out.mkdir(parents=True,exist_ok=True)
    a=merge_pairs(train,sat_train);b=merge_pairs(test,sat_test)
    if not a.slot.dt.year.eq(2024).all() or not b.slot.dt.year.eq(2022).all():raise ValueError("wrong years")
    if set(a.STATION)&set(b.STATION) or set(a.block)&set(b.block):raise ValueError("site/block overlap")
    if a.block.map(heldout).any() or not b.block.map(heldout).all():raise ValueError("wrong frozen blocks")
    if a.groupby("day").split.nunique().max()>1:raise ValueError("date leakage")
    for x in (a,b):
        for f in set(WEATHER+T+D):x[f]=pd.to_numeric(x[f],errors="coerce").replace([np.inf,-np.inf],np.nan)
    report=dict(status="regional_independent_year_block_satellite_increment_pilot",roles={},regimes={},
        scope="visibility-defined fog at stations; not 3D occupancy, fine-scale atmospheric truth or optical obscuration")
    predictions=[]
    for regime,ill in [("day",lambda d:d.solar_elevation_deg.ge(10)),("night",lambda d:d.solar_elevation_deg.le(-5))]:
        optical=D if regime=="day" else []
        required=REQUIRED+GEOM+T+optical
        def supported(d):return d[ill(d)&d.sat_seen.eq(True)&d.obs_scan_delta_min.le(30)&d.fog.isin([0,1])].dropna(subset=required).copy()
        tr=supported(a[a.split.eq("train")]);ca=supported(a[a.split.eq("cal")]);te=supported(b)
        row=dict(status="blocked_label_support",train=counts(tr),cal=counts(ca),test=counts(te),
                 parent_illumination_rows={"train":int(ill(a[a.split.eq("train")]).sum()),"cal":int(ill(a[a.split.eq("cal")]).sum()),"test":int(ill(b).sum())})
        report["regimes"][regime]=row
        if not (enough(tr,30) and enough(ca,15) and enough(te,30)):continue
        sets={"era5":WEATHER,"satellite":GEOM+T+optical,"era5_thermal":WEATHER+T}
        if optical:sets["era5_thermal_reflectance"]=WEATHER+T+optical
        prev=float(tr.fog.mean());row.update(status="evaluated",training_prevalence=prev,models={})
        for name,fs in sets.items():
            model=HistGradientBoostingClassifier(max_iter=100,max_leaf_nodes=9,min_samples_leaf=30,l2_regularization=5,early_stopping=False,random_state=12).fit(tr[fs],tr.fog)
            def raw(x):return logit(np.clip(model.predict_proba(x[fs])[:,1],1e-6,1-1e-6)).reshape(-1,1)
            calmodel=LogisticRegression(C=1.).fit(raw(ca),ca.fog)
            te["p_"+name]=calmodel.predict_proba(raw(te))[:,1]
            row["models"][name]=metrics(te.fog,te["p_"+name],prev)
        pairs=[("era5","era5_thermal")]
        if optical:pairs.append(("era5_thermal","era5_thermal_reflectance"));pairs.append(("era5","era5_thermal_reflectance"))
        row["paired_brier"]={x+"__"+y:{g:paired_delta(te,"p_"+x,"p_"+y,g) for g in ("day","STATION","block")} for x,y in pairs}
        row["within_native_column_time"]=concordance(te,["p_"+f for f in sets])
        te["illumination"]=regime;predictions.append(te)
    report["parent_counts"]={"train":counts(a[a.split.eq("train")]),"cal":counts(a[a.split.eq("cal")]),"test":counts(b)}
    report["source_support"]={name:{"rows":len(d),"satellite_matched":int(d.fog_sat.notna().sum()),"seen":int(d.sat_seen.eq(True).sum())} for name,d in [("2024",a),("2022",b)]}
    if predictions:pd.concat(predictions,ignore_index=True).to_csv(out/"predictions.csv.gz",index=False)
    (out/"metrics.json").write_text(json.dumps(report,indent=2,allow_nan=False));print(json.dumps(report,indent=2,allow_nan=False))
if __name__=="__main__":
    p=argparse.ArgumentParser();sub=p.add_subparsers(dest="mode",required=True)
    a=sub.add_parser("pairs");a.add_argument("csv");a.add_argument("--out",required=True);a.add_argument("--shard",type=int,required=True);a.add_argument("--nshards",type=int,default=4)
    b=sub.add_parser("benchmark")
    for k in ("train","test","sat-train","sat-test","out"):b.add_argument("--"+k,required=True)
    a=p.parse_args()
    if a.mode=="pairs":collocate(a.csv,a.out,a.shard,a.nshards)
    else:bench(a.train,a.test,a.sat_train,a.sat_test,a.out)
