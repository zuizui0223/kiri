"""V0.54: compare actual 18/36-level height support on fixed mountain rows."""
import argparse,json,pathlib,traceback
import numpy as np
import pandas as pd
from kiri.height_routes import AT_HEIGHT,route
from kiri.mountain_height_support import bracket,DIRECT
from kiri.profile_features import relative_humidity_water,feature_row
from kiri.era5_physics import physics
from kiri.extended_profile import LEVELS36,A36,B36,physics36
from scripts.weather_only_transfer import load,REQ
from scripts.external_profile_benchmark import counts
KEYS=["STATION","slot"]

def panel(path):
    d=load(path,2019)
    d=d[d.nominal_illumination.eq("night")].dropna(subset=REQ).copy()
    if len(d)!=13864:raise ValueError("unexpected pinned night panel")
    d["old_route"]=route(d)
    # Freeze geometry/support-based request set; do not select on observed fog.
    d=d[d.ELEVATION.ge(1500)|d.era5_lowest_height_offset_m.le(-300)|d.old_route.eq("unresolved_height")].copy()
    return d

def extract(path,out,shard,nshards=4,*,prepared=False):
    import xarray as xr
    from scripts.era5_model_levels import URI,ALIASES
    from scripts.era5_physical_field import SURFACE
    from scripts.era5_station_profiles import grid_index,NEEDED
    out=pathlib.Path(out);out.mkdir(parents=True,exist_ok=True)
    if prepared:
        d=pd.read_csv(path,dtype={"STATION":str},low_memory=False)
        d.slot=pd.to_datetime(d.slot,utc=True,errors="raise")
        if d.duplicated(KEYS).any() or not d.slot.dt.year.eq(2024).all() or not d.old_route.eq("unresolved_height").all():
            raise ValueError("wrong prepared 2024 extension requests")
        if not np.array_equal(route(d),d.old_route.to_numpy()):raise ValueError("changed request route")
    else:d=panel(path)
    slots=sorted(d.slot.unique())[shard::nshards];d=d[d.slot.isin(slots)]
    if d.empty:raise ValueError("empty predetermined shard")
    ds=xr.open_zarr(URI,chunks=None,storage_options={"token":"anon"})
    surf=xr.open_zarr(SURFACE,chunks=None,storage_options={"token":"anon"})
    lat,lon=ds.latitude.values,ds.longitude.values
    if not np.allclose(abs(np.diff(lat)),.25) or not np.allclose(np.diff(lon),.25):raise ValueError("grid")
    fields={}
    for k in NEEDED:
        names=[v for v in ALIASES[k] if v in ds and {"time","hybrid","latitude","longitude"}<=set(ds[v].dims)]
        if len(names)!=1:raise ValueError("field "+k)
        fields[k]=names[0]
    if ds[fields["geopotential_m2_s2"]].attrs.get("units") not in ("m**2 s**-2","m^2 s^-2","m2 s-2"):raise ValueError("height units")
    spnames=[k for k in ("surface_pressure","sp") if k in surf]
    if len(spnames)!=1 or surf[spnames[0]].attrs.get("units") not in ("Pa","pa"):raise ValueError("pressure units")
    rows=[];ledger=[]
    for ts,g in d.groupby("slot"):
        q=g.copy().reset_index(drop=True);r=dict(slot=ts.isoformat(),rows=len(q),status="failed")
        try:
            iy,ix=grid_index(q.LATITUDE,q.LONGITUDE,lat,lon)
            if np.any(abs(lat[iy]-q.era5_native_lat)>1e-6) or np.any(abs((lon[ix]-q.era5_native_lon+180)%360-180)>1e-6):raise ValueError("native replay mismatch")
            t=np.datetime64(ts.tz_convert(None),"s");z={}
            for k,v in fields.items():
                a=ds[v].sel(time=t,hybrid=LEVELS36).transpose("hybrid","latitude","longitude").values
                z[k]=a[:,iy,ix].copy();del a
            a=surf[spnames[0]].sel(time=t,latitude=lat,longitude=lon).transpose("latitude","longitude").values
            sp=a[iy,ix].copy();del a
            p18=physics(sp,*[z[k][-18:] for k in NEEDED[:5]])
            p36=physics36(sp,*[z[k] for k in NEEDED[:5]])
            half=A36[:,None]+B36[:,None]*sp[None,:];p=(half[1:]+half[:-1])/2
            rh36=relative_humidity_water(p,z["temperature_K"],z["specific_humidity_kg_kg"])
            rh18=relative_humidity_water(p18["pressure_pa"],z["temperature_K"][-18:],z["specific_humidity_kg_kg"][-18:])
            c=z["total_cloud_fraction"];c=np.where((c>=0)&(c<=1),c,np.nan)
            rec=[]
            for i,r0 in enumerate(q.itertuples()):
                ev=r0.ELEVATION;h18=p18["height_gpm"][:,i];h36=p36["height_gpm"][:,i]
                old=feature_row(h18,z["temperature_K"][-18:,i],rh18[:,i],p18["gridmean_lwc_g_m3"][:,i],
                    p18["gridmean_iwc_g_m3"][:,i],c[-18:,i],ev)
                if not np.allclose([old[k] for k in AT_HEIGHT],[getattr(r0,k) for k in AT_HEIGHT],rtol=1e-7,atol=1e-8,equal_nan=True):
                    raise ValueError("archived 18-level direct-feature mismatch")
                ground=float(p36["approx_model_ground_gpm"][i])
                v18=np.stack([rh18[:,i],c[-18:,i],p18["gridmean_lwc_g_m3"][:,i]])[:,::-1]
                v36=np.stack([rh36[:,i],c[:,i],p36["gridmean_lwc_g_m3"][:,i]])[:,::-1]
                a18,g18,x18=bracket(h18[::-1],v18,ev+2,ground)
                a36,g36,x36=bracket(h36[::-1],v36,ev+2,ground)
                a500,g500,x500=bracket(h36[::-1],v36,ev+2,ground,max_gap=500.)
                if (a18=="direct_bracket")!=(r0.old_route=="height_bracketed"):raise ValueError("archived route mismatch")
                if a18==a36=="direct_bracket" and not np.allclose(x18,x36,rtol=1e-7,atol=1e-8):raise ValueError("overlapping profile disagreement")
                rec.append(dict(reason18=a18,reason36=a36,reason36_gap500=a500,gap18_m=g18,gap36_m=g36,
                    model_ground_gpm=ground,highest18_gpm=h18[0],highest36_gpm=h36[0],
                    **{f"l18_{k}":float(v) for k,v in zip(DIRECT,x18)},
                    **{f"l36_{k}":float(v) for k,v in zip(DIRECT,x36)}))
            q=pd.concat([q[KEYS+["fog","ELEVATION","day","old_route","era5_lowest_height_offset_m"]],pd.DataFrame(rec)],axis=1)
            rows.append(q);r.update(status="ok",supported18=int(q.reason18.eq("direct_bracket").sum()),supported36=int(q.reason36.eq("direct_bracket").sum()))
        except Exception as e:r.update(error=repr(e),traceback=traceback.format_exc())
        ledger.append(r);(out/"ledger.json").write_text(json.dumps(ledger,indent=2));print(json.dumps({k:v for k,v in r.items() if k!="traceback"}),flush=True)
    if not rows:raise RuntimeError("no actual 36-level data")
    q=pd.concat(rows,ignore_index=True);q.to_csv(out/"mountain_height_pairs.csv.gz",index=False)
    r=dict(status="actual_36_level_mountain_pairs",shard=shard,planned_rows=len(d),matched_rows=len(q),planned_slots=len(ledger),successful_slots=sum(v["status"]=="ok" for v in ledger))
    (out/"summary.json").write_text(json.dumps(r,indent=2));print(json.dumps(r))
    if r["successful_slots"]<.8*len(ledger) or len(q)<.8*len(d):raise RuntimeError("acquisition gate")
def audit(parent,root,out):
    out=pathlib.Path(out);out.mkdir(parents=True,exist_ok=True)
    d=panel(parent)
    paths=sorted(pathlib.Path(root).rglob("mountain_height_pairs.csv.gz"))
    if len(paths)!=4:raise ValueError("four shards expected")
    q=pd.concat([pd.read_csv(p,dtype={"STATION":str}) for p in paths],ignore_index=True)
    q.slot=pd.to_datetime(q.slot,utc=True,errors="raise")
    if q.duplicated(KEYS).any():raise ValueError("duplicate")
    base=d[KEYS+["fog","ELEVATION","day","old_route","era5_lowest_height_offset_m"]]
    chk=base.merge(q,on=KEYS,how="left",validate="one_to_one",suffixes=("","_pair"),indicator=True)
    m=chk._merge.eq("both")
    if not chk.loc[m,"fog"].eq(chk.loc[m,"fog_pair"]).all() or not chk.loc[m,"old_route"].eq(chk.loc[m,"old_route_pair"]).all():raise ValueError("label/route mismatch")
    if len(q)!=m.sum():raise ValueError("unplanned rows")
    for key in ("reason18","reason36","reason36_gap500"):chk[key]=chk[key].fillna("acquisition_missing")
    def describe(g):
        r=dict(counts=counts(g),reasons={})
        for k in ("reason18","reason36","reason36_gap500"):
            r["reasons"][k]={str(v):int(n) for v,n in g[k].value_counts().items()}
        recovered=g.reason18.ne("direct_bracket")&g.reason36.eq("direct_bracket")&g.reason18.ne("acquisition_missing")
        z=g[recovered]
        r.update(recovered_rows=len(z),recovered_fog=int(z.fog.sum()),recovered_sites=int(z.STATION.nunique()),
            recovered_model_lwc_ge001=int(z.l36_lwc.ge(.01).sum()),recovered_median_lwc=float(z.l36_lwc.median()) if len(z) else None,
            additional_500m_bracket=int((g.reason36.ne("direct_bracket")&g.reason36_gap500.eq("direct_bracket")).sum()))
        return r
    report=dict(status="mountain_vertical_support_recovery_not_probability_validation",planned=len(d),acquired=len(q),groups={})
    for name,g in [("all_selected",chk),("high1500",chk[chk.ELEVATION.ge(1500)]),
       ("unresolved18",chk[chk.old_route.eq("unresolved_height")]),("above_lowest300",chk[chk.era5_lowest_height_offset_m.le(-300)])]:
        report["groups"][name]={k:describe(z) for k,z in [("all",g),("fog",g[g.fog.eq(1)]),("nonfog",g[g.fog.eq(0)])]}
    report["warning"]="2019 reused mountain observations. Direct fields are coarse ERA5 point-height interpolations, not measured droplets. 36-level recovery only addresses vertical information availability. 500m gap is a sensitivity, not accepted primary support. No new classifier, no use of 18-trained models on changed 36-level features, no global calibration or fine-scale atmospheric truth."
    chk.to_csv(out/"height_support_rows.csv.gz",index=False)
    (out/"summary.json").write_text(json.dumps(report,indent=2,allow_nan=False));print(json.dumps(report,allow_nan=False))
if __name__=="__main__":
    p=argparse.ArgumentParser();sub=p.add_subparsers(dest="mode",required=True)
    a=sub.add_parser("extract");a.add_argument("--parent",required=True);a.add_argument("--out",required=True);a.add_argument("--shard",required=True,type=int)
    a=sub.add_parser("audit");a.add_argument("--parent",required=True);a.add_argument("--root",required=True);a.add_argument("--out",required=True)
    q=p.parse_args()
    if q.mode=="extract":extract(q.parent,q.out,q.shard)
    else:audit(q.parent,q.root,q.out)
