"""Actual GFS 3-D liquid/ice cloud priors, no calibrated fog probability.
One frozen global scene at native 0.25-degree grid sampled to 1-degree output;
regional Sado grid retained at 0.25-degree. No below-model-ground extrapolation.
"""
import argparse,datetime as dt,json,pathlib
import numpy as np
import xarray as xr
from scripts.japan_weather_pilot import get,select_record,nearest_index,GFS
LEVELS=[1000,975,950,925,900,850,800,750,700,600,500,400,300]
PARAMS={"height_gpm":"HGT","temperature_K":"TMP","rh_percent":"RH",
        "cloud_fraction_percent":"TCDC","liquid_kg_kg":"CLWMR","ice_kg_kg":"ICMR"}
def field(stem,lines,key,lon,lat):
    import eccodes as ec
    hits=select_record(lines,key)
    if len(hits)!=1:raise ValueError(f"missing/ambiguous instantaneous {key}: {hits}")
    i=hits[0];start=int(lines[i][1]);end=int(lines[i+1][1])-1
    if not 0<end-start+1<=20_000_000:raise ValueError("invalid GRIB size")
    r=get(stem,headers={"Range":f"bytes={start}-{end}"},stream=True)
    try:
        if r.status_code!=206 or int(r.headers.get("Content-Length",0))!=end-start+1:raise ValueError("range not honored")
        raw=r.content
    finally:r.close()
    if len(raw)!=end-start+1:raise ValueError("short record")
    g=ec.codes_new_from_message(raw)
    try:
        v=ec.codes_get_array(g,"values")[nearest_index(g,lon,lat)].astype("float32")
        mv=ec.codes_get(g,"missingValue");v[(v==mv)|(abs(v)>1e10)]=np.nan
        meta={"index":":".join(lines[i]),"units":str(ec.codes_get(g,"units")),"bytes":len(raw)}
    finally:ec.codes_release(g)
    return v,meta

def run(out):
    out=pathlib.Path(out);out.mkdir(parents=True,exist_ok=True)
    init=dt.datetime(2024,5,31,18,tzinfo=dt.timezone.utc)
    stem=f"{GFS}/gfs.{init:%Y%m%d}/{init:%H}/atmos/gfs.t{init:%H}z.pgrb2.0p25.f006"
    lines=[v.split(":") for v in get(stem+".idx").text.splitlines() if v.strip()]
    sources=[(stem,lines)]
    supplement=stem.replace(".pgrb2.",".pgrb2b.")
    supplemental_error=None
    try:
        sources.append((supplement,[v.split(":") for v in get(supplement+".idx").text.splitlines() if v.strip()]))
    except Exception as e: supplemental_error=repr(e)
    lons=np.arange(-179.5,180,1.);lats=np.arange(-89.5,90,1.)
    x,y=np.meshgrid(lons,lats);n=x.size
    slon=np.arange(137.5,139.76,.25);slat=np.arange(37.,39.01,.25);sx,sy=np.meshgrid(slon,slat)
    lon=np.r_[x.ravel(),sx.ravel()];lat=np.r_[y.ravel(),sy.ravel()]
    ledger={"status":"acquiring","source":stem,"supplement":supplement,"supplement_error":supplemental_error,
            "valid_utc":"2024-06-01T00:00:00Z","fields":{},
            "available_profile_fields":{u:[":".join(v) for v in idx if len(v)>5 and v[3] in PARAMS.values() and ("mb" in v[4] or "hybrid" in v[4])] for u,idx in sources}}
    def save(): (out/"ledger.json").write_text(json.dumps(ledger,indent=2))
    def f(name,key,optional=False):
        for url,idx in sources:
            hits=select_record(idx,key)
            if len(hits)>1:
                raise ValueError(f"ambiguous field {url} {key}")
            if len(hits)==1:
                try:
                    v,m=field(url,idx,key,lon,lat);m["source"]=url;ledger["fields"][name]=m
                except Exception as e:
                    ledger["fields"][name]={"error":repr(e),"source":url};save();raise
                save();print(name,flush=True);return v
        ledger["fields"][name]={"status":"not_in_either_index","key":key};save()
        if optional:return np.full(len(lon),np.nan,dtype="float32")
        raise ValueError(f"missing required field {key}")
    ps=f("surface_pressure",("PRES","surface"));zs=f("model_surface_height",("HGT","surface"))
    d={k:[] for k in PARAMS}
    for lev in LEVELS:
        for name,param in PARAMS.items():d[name].append(f(f"{name}_{lev}",(param,f"{lev} mb"),optional=name in {"liquid_kg_kg","ice_kg_kg","cloud_fraction_percent"}))
    # Historical inventories may contain only lowest-hybrid condensate. Keep separate; no substitution.
    hybrid_liquid=f("hybrid1_liquid",("CLWMR","1 hybrid level"),optional=True)
    hybrid_ice=f("hybrid1_ice",("ICMR","1 hybrid level"),optional=True)
    d={k:np.stack(v) for k,v in d.items()}
    p=np.array(LEVELS)[:,None]*100.
    above=(p<=ps[None,:])&(d["height_gpm"]>=zs[None,:])&np.isfinite(d["height_gpm"])
    for k in d:d[k]=np.where(above,d[k],np.nan)
    d["liquid_kg_kg"]=np.where(d["liquid_kg_kg"]>=0,d["liquid_kg_kg"],np.nan)
    d["ice_kg_kg"]=np.where(d["ice_kg_kg"]>=0,d["ice_kg_kg"],np.nan)
    d["cloud_fraction_percent"]=np.where((d["cloud_fraction_percent"]>=0)&(d["cloud_fraction_percent"]<=100),d["cloud_fraction_percent"],np.nan)
    # Ideal-gas dry density approximation, grid-mean modeled liquid content,
    # not in-cloud conditional LWC or observed fog water.
    d["model_gridmean_lwc_g_m3"]=(1000*d["liquid_kg_kg"]*p/(287.05*d["temperature_K"])).astype("float32")
    for name,xx,yy,sl in [("global",lons,lats,slice(0,n)),("sado",slon,slat,slice(n,None))]:
        shape=(len(yy),len(xx))
        ds=xr.Dataset({k:(("pressure_hpa","lat","lon"),v[:,sl].reshape((len(LEVELS),)+shape)) for k,v in d.items()},
                coords={"pressure_hpa":LEVELS,"lat":yy,"lon":xx})
        ds["hybrid1_liquid_kg_kg"]=(("lat","lon"),hybrid_liquid[sl].reshape(shape))
        ds["hybrid1_ice_kg_kg"]=(("lat","lon"),hybrid_ice[sl].reshape(shape))
        ds["surface_pressure_pa"]=(("lat","lon"),ps[sl].reshape(shape))
        ds["model_surface_height_gpm"]=(("lat","lon"),zs[sl].reshape(shape))
        ds.attrs.update(status="GFS_model_priors_not_calibrated_fog_probability",source=stem,
            valid_utc=ledger["valid_utc"],native_spacing_deg=.25,
            output_spacing_deg=float(xx[1]-xx[0]),height_note="geopotential height not fine DEM; below-ground levels masked",
            phase_note="liquid and ice mixing ratios separate; cloud fraction is total phase")
        ds.to_netcdf(out/(name+"_profile.nc"),encoding={k:{"zlib":True,"complevel":3} for k in ds.data_vars})
    valid=np.isfinite(d["model_gridmean_lwc_g_m3"][:,:n])
    # Thresholds are sensitivity summaries of modeled grid-mean mass only.
    l=d["model_gridmean_lwc_g_m3"][:,:n]
    summary=dict(status="actual_global_3D_model_prior_not_fog_probability",global_columns=n,sado_columns=sx.size,
        pressure_levels=LEVELS,valid_voxels=int(valid.sum()),native_spacing_deg=.25,global_output_spacing_deg=1.,
        available_liquid_levels=[lev for lev,v in zip(LEVELS,valid) if v.any()],
        available_ice_levels=[lev for lev,v in zip(LEVELS,d["ice_kg_kg"][:,:n]) if np.isfinite(v).any()],
        hybrid1_liquid_valid_columns=int(np.isfinite(hybrid_liquid[:n]).sum()),
        modeled_positive_liquid_voxels={str(v):(int((l>=v).sum()) if valid.any() else None) for v in [.001,.01,.05]},
        warning="one model time; cannot infer observed cloud base, fog frequency, or calibrated probability")
    (out/"summary.json").write_text(json.dumps(summary,indent=2));print(json.dumps(summary,indent=2));ledger["status"]="ok_partial_phase" if not valid.any() else "ok";save()
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--out",required=True);run(p.parse_args().out)
