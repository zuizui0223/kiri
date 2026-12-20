"""V0.57: actual 3x3 native-column support audit at fixed 2019 station heights."""
import argparse,json,pathlib,traceback
import numpy as np
import pandas as pd
from kiri.neighbor_height import stencil,distance_km,candidates
from kiri.mountain_height_support import bracket
from kiri.extended_profile import LEVELS36,A36,B36,physics36
from kiri.profile_features import relative_humidity_water
from scripts.mountain_extended_height import panel
from scripts.external_profile_benchmark import counts,enough
from kiri.transfer_decomposition import auc_parts
KEYS=["STATION","slot"]

def read(path):
    d=pd.read_csv(path,dtype={"STATION":str},low_memory=False)
    d.slot=pd.to_datetime(d.slot,utc=True,errors="raise")
    if d.duplicated(KEYS).any():raise ValueError("duplicate parent")
    return d
def parent_rows(parent,archived):
    d=panel(parent)
    a=read(archived)
    if len(d)!=2485 or len(a)!=2485:raise ValueError("wrong V0.54 frame")
    q=d.merge(a[KEYS+["fog","reason36","model_ground_gpm","l36_rh","l36_cover","l36_lwc"]],on=KEYS,validate="one_to_one",suffixes=("","_archive"))
    if len(q)!=len(d) or not q.fog.eq(q.fog_archive).all():raise ValueError("archived identity")
    return q.drop(columns="fog_archive")
def extract(parent,archived,out,shard,nshards=4):
    import xarray as xr
    from scripts.era5_model_levels import URI,ALIASES
    from scripts.era5_physical_field import SURFACE
    from scripts.era5_station_profiles import grid_index,NEEDED
    out=pathlib.Path(out);out.mkdir(parents=True,exist_ok=True)
    d=parent_rows(parent,archived);d=d[d.slot.isin(sorted(d.slot.unique())[shard::nshards])]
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
    frames=[];long=[];ledger=[]
    for ts,g in d.groupby("slot"):
        q=g.copy().reset_index(drop=True);r=dict(slot=ts.isoformat(),rows=len(q),status="failed")
        try:
            iy,ix=grid_index(q.LATITUDE,q.LONGITUDE,lat,lon)
            if np.any(abs(lat[iy]-q.era5_native_lat)>1e-6) or np.any(abs((lon[ix]-q.era5_native_lon+180)%360-180)>1e-6):raise ValueError("native center replay")
            st=[stencil(int(a),int(b),len(lat),len(lon)) for a,b in zip(iy,ix)]
            cols=sorted(set(x for v in st for x in v))
            ind={x:i for i,x in enumerate(cols)};ys,xs=np.asarray(cols).T
            t=np.datetime64(ts.tz_convert(None),"s");z={}
            for k,v in fields.items():
                a=ds[v].sel(time=t,hybrid=LEVELS36).transpose("hybrid","latitude","longitude").values
                z[k]=a[:,ys,xs].copy();del a
            a=surf[spnames[0]].sel(time=t,latitude=lat,longitude=lon).transpose("latitude","longitude").values
            sp=a[ys,xs].copy();del a
            p36=physics36(sp,*[z[k] for k in NEEDED[:5]])
            ph=A36[:,None]+B36[:,None]*sp[None,:]
            rh=relative_humidity_water((ph[1:]+ph[:-1])/2,z["temperature_K"],z["specific_humidity_kg_kg"])
            c=z["total_cloud_fraction"];c=np.where((c>=0)&(c<=1),c,np.nan)
            short=[];detail=[]
            for i,row in enumerate(q.itertuples(index=False)):
                target=row.ELEVATION+2.
                rs=[]
                for a,b in st[i]:
                    j=ind[(a,b)];ground=float(p36["approx_model_ground_gpm"][j])
                    h=p36["height_gpm"][:,j][::-1];v=np.stack([rh[:,j],c[:,j],p36["gridmean_lwc_g_m3"][:,j]])[:,::-1]
                    reason,gap,x=bracket(h,v,target,ground)
                    center=(a,b)==(iy[i],ix[i])
                    if center:
                        if reason!=row.reason36 or not np.isclose(ground,row.model_ground_gpm,rtol=1e-7,atol=1e-8,equal_nan=True):raise ValueError("center support replay")
                        if not np.allclose(x,[row.l36_rh,row.l36_cover,row.l36_lwc],rtol=1e-7,atol=1e-8,equal_nan=True):raise ValueError("center field replay")
                    rs.append(dict(STATION=row.STATION,slot=ts,center=bool(center),native_i=int(a),native_j=int(b),
                        native_lat=float(lat[a]),native_lon=float(lon[b]),distance_km=float(distance_km(row.LATITUDE,row.LONGITUDE,lat[a],lon[b])),
                        ground_gpm=ground,reason=reason,gap_m=gap,rh=float(x[0]),cover=float(x[1]),lwc=float(x[2])))
                short.append(candidates(rs,target));detail.extend(rs)
            frames.append(pd.concat([q[KEYS+["fog","reason36"]],pd.DataFrame(short)],axis=1))
            long.extend(detail);r.update(status="ok",candidate_rows=len(detail),recovered_neighbor_rows=sum(x["neighbor_count"]>0 for x in short))
        except Exception as e:r.update(error=repr(e),traceback=traceback.format_exc())
        ledger.append(r);(out/"ledger.json").write_text(json.dumps(ledger,indent=2));print(json.dumps({k:v for k,v in r.items() if k!="traceback"}),flush=True)
    if not frames:raise RuntimeError("no actual neighboring profiles")
    v=pd.concat(frames,ignore_index=True)
    v.to_csv(out/"neighbor_summary.csv.gz",index=False)
    pd.DataFrame(long).to_csv(out/"neighbor_columns.csv.gz",index=False)
    r=dict(status="actual_neighbor_column_pairs",shard=shard,planned_rows=len(d),matched_rows=len(v),planned_slots=len(ledger),successful_slots=sum(x["status"]=="ok" for x in ledger))
    (out/"summary.json").write_text(json.dumps(r,indent=2));print(json.dumps(r))
    if len(v)<.8*len(d) or r["successful_slots"]<.8*len(ledger):raise RuntimeError("acquisition gate")

def describe(q):
    z=q[q.neighbor_count.gt(0)].copy()
    r=dict(counts=counts(q),neighbor_supported=counts(z),coverage=len(z)/len(q) if len(q) else None,
        positive_coverage=float(z.fog.sum()/q.fog.sum()) if q.fog.sum() else None,
        acquisition_missing=int(q.neighbor_count.isna().sum()))
    if not len(z):return r
    r["candidate_counts"]={str(k):int(v) for k,v in z.neighbor_count.value_counts().items()}
    r["median_neighbor_lwc_range"]=float((z.neighbor_lwc_max-z.neighbor_lwc_min).median())
    r["proxies"]={}
    for key in ("nearest","ground_match","idw"):
        p=key+"_lwc";x=z.copy()
        x["_rank"]=x[p]/(1+x[p])
        a=dict(median_distance_km=float(z[key+"_distance_km"].median()),
            median_ground_offset_m=float((z.ELEVATION+2-z[key+"_ground_gpm"]).median()),
            threshold001={str(int(y)):dict(n=len(g),above=int(g[p].ge(.01).sum())) for y,g in z.groupby("fog")},
            gate=enough(z,30),ranking=auc_parts(x,"_rank","STATION") if enough(z,30) else None)
        m=z.reason36.eq("direct_bracket")
        v=z[m].copy()
        if len(v):
            a["central_common"]=dict(counts=counts(v),lwc_median_abs_difference=float((v[p]-v.l36_lwc).abs().median()),
                threshold_disagreement=float(v[p].ge(.01).ne(v.l36_lwc.ge(.01)).mean()))
            if enough(v,30):
                v["_center_rank"]=v.l36_lwc/(1+v.l36_lwc);v["_neighbor_rank"]=v[p]/(1+v[p])
                a["central_common"]["ranking"]={"central":auc_parts(v,"_center_rank","STATION"),"neighbor":auc_parts(v,"_neighbor_rank","STATION")}
        r["proxies"][key]=a
    return r
def audit(parent,archived,root,out):
    out=pathlib.Path(out);out.mkdir(parents=True,exist_ok=True)
    d=parent_rows(parent,archived)
    paths=sorted(pathlib.Path(root).rglob("neighbor_summary.csv.gz"))
    if len(paths)!=4:raise ValueError("four shards required")
    a=pd.concat([read(p) for p in paths],ignore_index=True)
    if a.duplicated(KEYS).any():raise ValueError("duplicate neighbor result")
    q=d[KEYS+["fog","ELEVATION","day","reason36","l36_lwc"]].merge(a,on=KEYS,how="left",validate="one_to_one",suffixes=("","_pair"),indicator=True)
    m=q._merge.eq("both")
    if m.sum()!=len(a) or not q.loc[m,"fog"].eq(q.loc[m,"fog_pair"]).all() or not q.loc[m,"reason36"].eq(q.loc[m,"reason36_pair"]).all():raise ValueError("row replay")
    report=dict(status="mountain_neighbor_height_support_not_local_weather",planned=len(d),acquired=len(a),groups={})
    for k,z in [("all",q),("below_model_ground",q[q.reason36.eq("below_model_ground")]),("below_lowest_center",q[q.reason36.eq("below_lowest_center")]),("central_direct",q[q.reason36.eq("direct_bracket")])]:
        report["groups"][k]=describe(z)
    report["warning"]="Adjacent columns provide candidate atmospheric analogues, not actual point-height weather at the station. No below-ground extrapolation; same target absolute height, max 250m vertical gap, max 50km horizontal distance, no learned selection. Land/sea, valley connectivity and wind transport not established; candidate retrieval is not a local physical interpolation. Reused 2019 panel, only 11 fog labels below estimated model ground before retrieval; subgroup accuracy gate may fail. No replacement of center values, global calibration, or fine-scale release."
    q.to_csv(out/"neighbor_height_audit.csv.gz",index=False)
    (out/"summary.json").write_text(json.dumps(report,indent=2,allow_nan=False));print(json.dumps(report,allow_nan=False))
if __name__=="__main__":
    p=argparse.ArgumentParser();sub=p.add_subparsers(dest="mode",required=True)
    for m in ("extract","audit"):
        a=sub.add_parser(m)
        for k in ("parent","archived","out"):a.add_argument("--"+k,required=True)
        if m=="extract":a.add_argument("--shard",type=int,required=True)
        else:a.add_argument("--root",required=True)
    q=vars(p.parse_args());m=q.pop("mode");globals()[m](**q)
