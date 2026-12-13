"""V0.84 DSM terrain context transfer, source-only fit on fixed station panels."""
import argparse,concurrent.futures,json,pathlib,tempfile
import numpy as np
import pandas as pd
from kiri.fog_terrain_context import sample_points,context,native_center,LOCAL,CELL,NATIVE
from kiri.exposure_climate_cv import fit_predict,zone_gain
from kiri.temporal_exposure import rate_metrics
from scripts.fog_pair_model_contrast_audit import climate_source,PAIR
from scripts.fog_pair_year_recurrence import frozen,YEARS
from scripts.fog_diel_source_calibration import RICH
from scripts.fog_spatial_residual_transfer import reference2017

def plan(root,source_exposure,source_climate,target_climate,out):
    out=pathlib.Path(out);out.mkdir(parents=True,exist_ok=True)
    _,s,_=frozen(root)
    a=climate_source(source_exposure,source_climate,s)
    b=pd.read_csv(pathlib.Path(target_climate)/"site_predictors_2017.csv.gz",dtype={"STATION":str,"block":str,"zone":str})
    if len(a)!=99 or len(b)!=412 or set(a.STATION)&set(b.STATION) or set(a.block)&set(b.block) or not set(s.id)<=set(b.STATION):
        raise ValueError("plan identity")
    cols=["STATION","LATITUDE","LONGITUDE","ELEVATION","zone","block"]
    q=pd.concat([a[cols].assign(panel="source2019"),b[cols].assign(panel="target2017")],ignore_index=True)
    if len(q)!=511 or q.STATION.duplicated().any() or q.block.duplicated().any():raise ValueError("station identity")
    q.sort_values("STATION").to_csv(out/"stations.csv",index=False)
    print(json.dumps(dict(status="frozen_static_terrain_plan",source=99,target=412,stations=511)))

def read_plan(root):
    q=pd.read_csv(pathlib.Path(root)/"stations.csv",dtype={"STATION":str,"block":str,"zone":str})
    if len(q)!=511 or q.STATION.duplicated().any() or q.panel.value_counts().to_dict()!={"target2017":412,"source2019":99}:
        raise ValueError("plan")
    return q

def acquire(root,out,shard):
    import rasterio as rio
    from pyproj import Transformer
    from scripts.global_tile_pilot import urls
    from scripts.global_visibility import session,get
    out=pathlib.Path(out);out.mkdir(parents=True,exist_ok=True)
    p=read_plan(root).sort_values("STATION").iloc[shard::12]
    chunks=[];rs={}
    for r in p.to_dict("records"):
        lon,lat,rad=sample_points(r["LONGITUDE"],r["LATITUDE"])
        rs[r["STATION"]]=rad
        chunks.append(pd.DataFrame(dict(STATION=r["STATION"],idx=np.arange(len(lon)),lon=lon,lat=lat)))
    q=pd.concat(chunks,ignore_index=True)
    q["z"]=np.nan
    q["west"]=np.floor((q.lon+180)%360-180).astype(int)
    q["south"]=np.floor(q.lat).astype(int)
    valid=q.lat.ge(-90)&q.lat.lt(90)
    def one(w,b,g):
        url,_=urls(int(w),int(b))
        rec=dict(west=int(w),south=int(b),url=url,points=len(g),status="failed")
        vals=np.full(len(g),np.nan)
        try:
            with session() as sess,tempfile.TemporaryDirectory() as tmp:
                p=pathlib.Path(tmp)/"tile.tif";p.write_bytes(get(sess,url).content)
                with rio.open(p) as ds:
                    if ds.crs is None:raise ValueError("missing CRS")
                    tr=Transformer.from_crs("EPSG:4326",ds.crs,always_xy=True)
                    a,c=tr.transform(g.lon.to_numpy(float),g.lat.to_numpy(float))
                    vals=np.array([np.nan if np.ma.is_masked(v[0]) else float(v[0]) for v in ds.sample(zip(a,c),indexes=1,masked=True)])
                    inside=(a>=ds.bounds.left)&(a<ds.bounds.right)&(c>ds.bounds.bottom)&(c<=ds.bounds.top)
                    vals=np.where(inside&np.isfinite(vals)&(vals>=-500)&(vals<9000),vals,np.nan)
                    rec.update(status="ok",valid=int(np.isfinite(vals).sum()))
        except Exception as e:rec["error"]=repr(e)
        return g.index,vals,rec
    ledger=[]
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
        fs=[ex.submit(one,w,b,g) for (w,b),g in q[valid].groupby(["west","south"])]
        for f in concurrent.futures.as_completed(fs):
            ix,v,r=f.result();q.loc[ix,"z"]=v;ledger.append(r)
    by={sid:g.sort_values("idx") for sid,g in q.groupby("STATION")}
    rows=[]
    for r in p.to_dict("records"):
        sid=r["STATION"];g=by[sid]
        if not np.array_equal(g.idx,np.arange(len(g))):raise ValueError("point order")
        rows.append(dict(**r,**context(g.z.to_numpy(),rs[sid],g.lat.to_numpy(),r["ELEVATION"])))
    d=pd.DataFrame(rows);d.to_csv(out/"terrain.csv.gz",index=False)
    (out/"ledger.json").write_text(json.dumps(ledger,indent=2))
    print(json.dumps(dict(status="actual_dsm_context",shard=shard,stations=len(d),tiles=len(ledger),successful_tiles=sum(r["status"]=="ok" for r in ledger),local=int(d.local_gate.sum()),cell=int(d.cell_gate.sum()))))

def native(root,out):
    """Inventory the same ARCO store, accept only explicit surface geopotential."""
    import xarray as xr
    from scripts.era5_physical_field import SURFACE
    from scripts.era5_station_profiles import grid_index
    out=pathlib.Path(out);out.mkdir(parents=True,exist_ok=True)
    q=read_plan(root)
    q["era5_ground_m"]=np.nan;q["native_gate"]=False
    q["station_minus_era5_ground_m"]=np.nan
    r=dict(status="unavailable",source=SURFACE)
    try:
        ds=xr.open_zarr(SURFACE,chunks=None,storage_options={"token":"anon"})
        candidates=[]
        for k in ("geopotential_at_surface","surface_geopotential","geopotential_surface","geopotential"):
            if k in ds and set(ds[k].dims) in ({"latitude","longitude"},{"time","latitude","longitude"}):
                if ds[k].attrs.get("units") in ("m**2 s**-2","m^2 s^-2","m2 s-2","m**2/s**2"):
                    candidates.append(k)
        r["candidates"]=candidates
        if len(candidates)!=1:raise ValueError("unambiguous surface geopotential unavailable")
        a=ds[candidates[0]]
        iy,ix=grid_index(q.LATITUDE,q.LONGITUDE,ds.latitude.values,ds.longitude.values)
        if "time" in a.dims:
            v=[]
            for ts in ("2017-01-01T00:00:00","2019-01-01T00:00:00"):
                v.append(a.sel(time=np.datetime64(ts,"s")).transpose("latitude","longitude").values[iy,ix]/9.80665)
            if not np.allclose(v[0],v[1],rtol=0,atol=.01,equal_nan=True):raise ValueError("nonstatic geopotential")
            z=v[0]
        else:z=a.transpose("latitude","longitude").values[iy,ix]/9.80665
        ok=np.isfinite(z)&(z>=-500)&(z<9000)
        q["era5_ground_m"]=np.where(ok,z,np.nan);q["native_gate"]=ok
        q["station_minus_era5_ground_m"]=q.ELEVATION-q.era5_ground_m
        r.update(status="actual_era5_surface_geopotential",variable=candidates[0],supported=int(ok.sum()))
    except Exception as e:r["error"]=repr(e)
    q[["STATION","era5_ground_m","station_minus_era5_ground_m","native_gate"]].to_csv(out/"native.csv.gz",index=False)
    (out/"summary.json").write_text(json.dumps(r,indent=2));print(json.dumps(r))

def attach(q,t):
    keep=["STATION","local_gate","cell_gate","native_gate",*LOCAL,*CELL,*NATIVE]
    z=q.merge(t[keep],on="STATION",validate="many_to_one")
    if len(z)!=len(q):raise ValueError("terrain join")
    return z

def predictions(a,b,sets,exclude):
    z=b.copy()
    for k in sets:z["pred_"+k]=np.nan
    for zone,g in z.groupby("zone") if exclude else [("all",z)]:
        tr=a[a.zone.ne(zone)] if exclude else a
        if len(tr)<30 or tr.zone.nunique()<5 or tr.observed_frequency.gt(0).sum()<5:return None
        for k,fs in sets.items():z.loc[g.index,"pred_"+k]=fit_predict(tr[fs],tr.observed_frequency,g[fs])
    if not np.isfinite(z[["pred_"+k for k in sets]].to_numpy(float)).all():raise ValueError("incomplete prediction")
    return z

def site_summary(z,sets):
    v=z[z.reference_gate].copy()
    r=dict(sites=len(v),zones=int(v.zone.nunique()),models={},gains={})
    if len(v)<30 or v.zone.nunique()<5 or v.reference.gt(0).sum()<5:return r
    y=v.reference.to_numpy(float)
    r["models"]={k:rate_metrics(y,v["pred_"+k]) for k in sets}
    r["gains"]={k:zone_gain(y,v.pred_rich,v["pred_"+k],v.zone) for k in sets if k!="rich"}
    return r

def run(root,source_exposure,source_climate,target_climate,planroot,plan2017,annual,climate,pairs,terrain,native_root,out):
    out=pathlib.Path(out);out.mkdir(parents=True,exist_ok=True)
    _,s,q=frozen(root)
    a=climate_source(source_exposure,source_climate,s)
    b=pd.read_csv(pathlib.Path(target_climate)/"site_predictors_2017.csv.gz",dtype={"STATION":str,"block":str,"zone":str})
    c=pd.read_csv(pathlib.Path(climate)/"site_year_climate.csv.gz",dtype={"STATION":str,"block":str,"zone":str})
    files=sorted(pathlib.Path(terrain).rglob("terrain.csv.gz"))
    if len(files)!=12:raise ValueError("12 terrain shards")
    t=pd.concat([pd.read_csv(p,dtype={"STATION":str,"block":str,"zone":str}) for p in files],ignore_index=True)
    n=pd.read_csv(pathlib.Path(native_root)/"native.csv.gz",dtype={"STATION":str})
    plan=read_plan(planroot)
    if len(t)!=511 or t.STATION.duplicated().any() or set(t.STATION)!=set(plan.STATION) or len(n)!=511 or n.STATION.duplicated().any():
        raise ValueError("terrain denominator")
    t=t.merge(n,on="STATION",validate="one_to_one")
    ck=t.merge(plan,on="STATION",validate="one_to_one",suffixes=("","_plan"))
    for k in ("LATITUDE","LONGITUDE","ELEVATION"):
        if not np.allclose(ck[k],ck[k+"_plan"],atol=1e-10,rtol=0):raise ValueError("geometry drift")
    a,b,c=attach(a,t),attach(b,t),attach(c,t)
    specs={"local":(["local_gate"],{"rich":RICH,"terrain":RICH+list(LOCAL)}),
           "cell_proxy":(["cell_gate"],{"rich":RICH,"cell_proxy":RICH+list(CELL)}),
           "local_cell":(["local_gate","cell_gate"],{"rich":RICH,"terrain":RICH+list(LOCAL),"cell_proxy":RICH+list(CELL),"combined":RICH+list(LOCAL)+list(CELL)}),
           "actual_native":(["native_gate"],{"rich":RICH,"native":RICH+list(NATIVE)}),
           "local_native":(["local_gate","native_gate"],{"rich":RICH,"terrain":RICH+list(LOCAL),"native":RICH+list(NATIVE),"combined":RICH+list(LOCAL)+list(NATIVE)})}
    report=dict(status="static_terrain_context_transfer",support={p:{k:int(g[k].sum()) for k in ("local_gate","cell_gate","native_gate")} for p,g in t.groupby("panel")},native=json.loads((pathlib.Path(native_root)/"summary.json").read_text()),groups={})
    predictions_by={};rows=[]
    for name,(gates,sets) in specs.items():
        tr=a[a[gates].all(axis=1)].copy()
        report["groups"][name]=dict(source=len(tr),source_zones=int(tr.zone.nunique()),target2017=int(b[gates].all(axis=1).sum()),modes={})
        if len(tr)<30 or tr.zone.nunique()<5 or tr.observed_frequency.gt(0).sum()<5:continue
        for mode,ex in (("source_only",False),("exclude_target_zone",True)):
            fits={}
            for year,z in [(2017,b),*((yr,c[c.year.eq(yr)]) for yr in YEARS)]:
                u=z[z[gates].all(axis=1)].copy().reset_index(drop=True)
                if not len(u):break
                v=predictions(tr,u,sets,ex)
                if v is None:break
                fits[year]=v
            if len(fits)!=3:continue
            predictions_by[name,mode]=fits
    # Reference outcomes opened only after static features and predictions.
    ref=reference2017(plan2017,annual)
    pp=pd.read_csv(pathlib.Path(pairs)/"pair_model_common_calendar.csv.gz",dtype={"station_a":str,"station_b":str})
    if len(pp)!=140 or pp.duplicated(PAIR+["year"]).any():raise ValueError("reference pairs")
    tables=[];pairtables=[]
    for (name,mode),fits in predictions_by.items():
        sets=specs[name][1]
        v=fits[2017].merge(ref,on="STATION",validate="one_to_one")
        rr=dict(site=site_summary(v,sets),pairs={})
        tables.append(v.assign(terrain_design=name,mode=mode))
        parts=[]
        for yr in YEARS:
            z=pp[pp.year.eq(yr)].copy();a0=fits[yr].set_index("STATION")
            for k in sets:z["terrain_"+k]=z.station_a.map(a0["pred_"+k])-z.station_b.map(a0["pred_"+k])
            parts.append(z.assign(terrain_design=name,mode=mode))
        z=pd.concat(parts,ignore_index=True);pairtables.append(z)
        for (cal,method),g in z.groupby(["caliper","method"]):
            rr["pairs"][cal+"__"+method]={}
            for subset,x in (("all",g),("climate_both_years",g[g.climate_both_years])):
                y=x.pivot(index=["station_a","station_b"],columns="year",values="reference").reindex(columns=YEARS).to_numpy(float)
                values={}
                for k in sets:
                    values[k]=x.pivot(index=["station_a","station_b"],columns="year",values="terrain_"+k).reindex(columns=YEARS).to_numpy(float)
                ok=np.isfinite(y).all(axis=1)
                for p in values.values():ok&=np.isfinite(p).all(axis=1)
                d=ok&(abs(y)>1e-12).all(axis=1)
                rr["pairs"][cal+"__"+method][subset]=dict(selected=len(y),both_evaluable=int(ok.sum()),both_distinct=int(d.sum()),both_correct={k:int((d&(p*y>1e-12*abs(y)).all(axis=1)).sum()) for k,p in values.items()})
        report["groups"][name]["modes"][mode]=rr
    t.to_csv(out/"terrain_context.csv.gz",index=False)
    if tables:pd.concat(tables,ignore_index=True).to_csv(out/"terrain_site_predictions.csv.gz",index=False)
    if pairtables:pd.concat(pairtables,ignore_index=True).to_csv(out/"terrain_pair_predictions.csv.gz",index=False)
    report["warning"]="Fixed99 high-coverage source2019 and412 target2017 stations; 71 frozen endpoints subset. Label-free DSM sample context, 250m geodesic points within5km, center agreement<=100m, >=90% coverage each radius. Native .25deg nearest-cell DSM proxy from13x13 sample points (cos latitude weighted mean), not model orography; missing ocean tiles remain missing. Actual ERA5 surface geopotential accepted only on explicit recognized variable and units, static across2017/19 if time dimension; unavailable kept separate. Fixed rich ridge10 versus terrain extensions on common complete subsets, no target fit or candidate selection. Exclude-target-zone sensitivity; all support changes disclosed. Same disjoint site reference V0.83, pair reference V0.82, source pooled sparse rates differ from reference. Site-zone gains descriptive; selected recurrent pairs dependent. DSM includes canopy/buildings; TPI/relief not measured drainage; no causal, physical annual or biological map inference."
    (out/"summary.json").write_text(json.dumps(report,indent=2,allow_nan=False));print(json.dumps(report,allow_nan=False))
if __name__=="__main__":
    p=argparse.ArgumentParser();sub=p.add_subparsers(dest="mode",required=True)
    for mode,fields in {"plan":["root","source-exposure","source-climate","target-climate","out"],"acquire":["root","out"],"native":["root","out"],"run":["root","source-exposure","source-climate","target-climate","planroot","plan2017","annual","climate","pairs","terrain","native-root","out"]}.items():
        a=sub.add_parser(mode)
        for k in fields:a.add_argument("--"+k,required=True)
        if mode=="acquire":a.add_argument("--shard",required=True,type=int)
    a=vars(p.parse_args());mode=a.pop("mode");globals()[mode](**a)
