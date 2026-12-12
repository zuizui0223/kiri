"""Real GBIF x pinned V0.20 raster support pilot; never a calibrated fog analysis."""
import argparse, hashlib, io, json, math, pathlib, tempfile, zipfile
import numpy as np
import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry
from kiri.inverse_sdm import iter_po_panels, screen_one, finalize

GROUPS={"plants":6,"insects":216,"fungi":5,"amphibians":131}
CONTROLS=["temperature","precipitation","elevation","roughness","total_cloud"]
BASE="https://api.gbif.org/v1/occurrence/search"
WC="https://geodata.ucdavis.edu/climate/worldclim/2_1/base/wc2.1_5m_bio.zip"
MAX_RECORDS=12000
N=40
YEAR=2024

def session():
    s=requests.Session()
    s.headers["User-Agent"]="kiri-research-inverse-sdm-pilot/0.2"
    s.mount("https://",HTTPAdapter(max_retries=Retry(total=3,backoff_factor=1,
        status_forcelist=[429,500,502,503,504],allowed_methods=["GET"])))
    return s

def climate(s,root):
    p=root/"worldclim.zip"
    with s.get(WC,stream=True,timeout=(20,120)) as r:
        r.raise_for_status()
        with p.open("wb") as f:
            for b in r.iter_content(1024*1024):f.write(b)
    h=hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda:f.read(1024*1024),b""):h.update(b)
    with zipfile.ZipFile(p) as z:
        for k in (1,12):
            name=f"wc2.1_5m_bio_{k}.tif"
            matches=[v for v in z.namelist() if pathlib.PurePosixPath(v).name==name]
            if len(matches)!=1:raise ValueError("WorldClim file: "+name)
            with z.open(matches[0]) as a,(root/name).open("wb") as b:
                while chunk:=a.read(1024*1024):b.write(chunk)
    return h.hexdigest()

def cells_from_raster(path,climroot):
    import rasterio as rio
    with rio.open(path) as f:
        if f.crs.to_epsg()!=4326 or f.shape!=(1200,1200):
            raise ValueError("expected pinned one-degree 3arcsec tile")
        w,s,e,n=f.bounds
        if not (np.isclose(e-w,1) and np.isclose(n-s,1) and
                np.isclose(f.transform.a,1/1200) and np.isclose(f.transform.e,-1/1200) and
                f.transform.b==0 and f.transform.d==0):
            raise ValueError("unexpected geometry")
        if f.tags().get("status")!="sampled_model_diagnostics_not_annual_fog_climatology":
            raise ValueError("wrong exposure product")
        def read(k):return f.read(f.descriptions.index(k)+1)
        dem=read("surface_DSM_m")
        fog=read("all112_exceedance_0p01")
        cov=read("all112_coverage")
        cloud=read("all112_mean_total_cloud_fraction")
        ccov=read("all112_cloud_fraction_coverage")
    tile=f"{w:.3f}_{s:.3f}"
    rows=[]
    step=1200//N
    for iy in range(N):
        for ix in range(N):
            sl=(slice((N-1-iy)*step,(N-iy)*step),slice(ix*step,(ix+1)*step))
            z=dem[sl];fc=fog[sl];c=cov[sl];cl=cloud[sl];cc=ccov[sl]
            land=np.isfinite(z)
            if land.mean()<.25:continue
            good=land & np.isfinite(fc)&np.isfinite(cl)&(c>=.8)&(cc>=.8)
            # Joint fraction of supported land pixels multiplied by temporal coverage,
            # not a measure of fog probability.
            support=float(np.where(good,np.minimum(c,cc),0).sum()/land.sum())
            if support<.8:continue
            # Freeze 0.1deg blocks and a 0.2deg buffer separating east/west partitions.
            bx=ix//4;by=iy//4
            if bx in (4,5):continue
            split="discovery" if bx<4 else "validation"
            rows.append(dict(cell_id=f"{tile}:{ix}:{iy}",region=f"{tile}:{split}",
                block=f"{tile}:{bx}:{by}",split=split,ix=ix,iy=iy,lon=w+(ix+.5)/N,
                lat=s+(iy+.5)/N,coverage=support,land_fraction=float(land.mean()),
                fog=float(fc[good].mean()),total_cloud=float(cl[good].mean()),
                elevation=float(z[good].mean()),roughness=float(z[good].std())))
    if not rows:return pd.DataFrame(),(w,s,e,n)
    d=pd.DataFrame(rows)
    for name,k in [("temperature",1),("precipitation",12)]:
        with rio.open(climroot/f"wc2.1_5m_bio_{k}.tif") as f:
            if f.crs.to_epsg()!=4326:raise ValueError("unexpected WorldClim CRS")
            d[name]=[float(v[0]) if not np.ma.is_masked(v[0]) else np.nan
                     for v in f.sample(zip(d.lon,d.lat),masked=True)]
            if f.nodata is not None:d.loc[d[name].eq(f.nodata),name]=np.nan
    d=d[np.isfinite(d[CONTROLS]).all(axis=1)&d.temperature.between(-90,65)&
        d.precipitation.between(0,20000)].copy()
    return d,(w,s,e,n)

def get(s,params):
    r=s.get(BASE,params=params,timeout=(15,90));r.raise_for_status()
    return r.json()

def acquire(s,taxon,bounds):
    w,so,e,n=bounds
    params=dict(taxonKey=taxon,year=YEAR,decimalLongitude=f"{w},{e}",
        decimalLatitude=f"{so},{n}",hasCoordinate="true",hasGeospatialIssue="false",
        occurrenceStatus="PRESENT",basisOfRecord="HUMAN_OBSERVATION",
        coordinateUncertaintyInMeters="0,500")
    count=int(get(s,dict(params,limit=0))["count"])
    meta=dict(api_count=count,params=params,status="complete")
    if count>MAX_RECORDS:return [],dict(meta,status="blocked_api_cap")
    records=[];keys=set()
    for offset in range(0,count,300):
        r=get(s,dict(params,limit=min(300,count-offset),offset=offset))
        if int(r["count"])!=count:
            return [],dict(meta,status="blocked_mutating_count")
        for rec in r["results"]:
            key=rec.get("key")
            if key is None or key in keys:return [],dict(meta,status="blocked_pagination")
            keys.add(key);records.append(rec)
    if len(records)!=count:return [],dict(meta,status="blocked_short_download",received=len(records))
    return records,meta

def assign_records(records,cells,bounds,group):
    w,s,e,n=bounds
    lut={(int(r.ix),int(r.iy)):r.cell_id for r in cells.itertuples()} if len(cells) else {}
    rows=[];n_valid=n_inside=n_support=0
    for r in records:
        try:
            x,y,u=float(r["decimalLongitude"]),float(r["decimalLatitude"]),float(r["coordinateUncertaintyInMeters"])
            sp,ds=str(r["speciesKey"]),str(r["datasetKey"])
            if not (w<=x<e and s<=y<n and 0<u<=500 and sp.isdigit() and ds not in ("","None")):continue
        except (KeyError,ValueError,TypeError):continue
        if str(r.get("degreeOfEstablishment") or "").upper() in {"CULTIVATED","CAPTIVE"}:continue
        if str(r.get("establishmentMeans") or "").upper() in {"CULTIVATED","CAPTIVE","MANAGED"}:continue
        n_valid+=1
        ix=int(math.floor((x-w)*N));iy=int(math.floor((y-s)*N))
        # Conservative circle must fit within assigned grid cell. Small-angle
        # conversion uses the smaller longitudinal scale at the cell edge.
        dx=min(x-(w+ix/N),w+(ix+1)/N-x)*110000*math.cos(math.radians(max(abs(s+iy/N),abs(s+(iy+1)/N))))
        dy=min(y-(s+iy/N),s+(iy+1)/N-y)*110000
        if min(dx,dy)<u:continue
        n_inside+=1
        cid=lut.get((ix,iy))
        if cid is None:continue
        n_support+=1
        # Same data publisher dataset and broad taxonomic group. Still not guaranteed
        # same protocol or effort; cannot be interpreted as ecological absence.
        rows.append(dict(panel_id=f"{w:.3f}_{s:.3f}:{group}:{ds}",species_id=sp,cell_id=cid))
    out=pd.DataFrame(rows,columns=["panel_id","species_id","cell_id"]).drop_duplicates()
    return out,dict(valid_records=n_valid,uncertainty_fits_cell=n_inside,
        supported_records=n_support,unique_species_panel_cells=len(out),
        species=int(out.species_id.nunique()),dataset_panels=int(out.panel_id.nunique()))

def run(root,out):
    out=pathlib.Path(out);out.mkdir(parents=True,exist_ok=True)
    paths=sorted(pathlib.Path(root).rglob("*_2019_2025_sampled.tif"))
    if len(paths)!=1:raise ValueError("expected exactly one pinned V0.20 tile per job")
    s=session()
    with tempfile.TemporaryDirectory() as tmp:
        h=climate(s,pathlib.Path(tmp))
        cells,bounds=cells_from_raster(paths[0],pathlib.Path(tmp))
    ledger=[];oc=[]
    for group,taxon in GROUPS.items():
        try:
            raw,m=acquire(s,taxon,bounds)
            d,counts=assign_records(raw,cells,bounds,group)
            m.update(counts);oc.append(d)
        except (requests.RequestException,ValueError,KeyError) as exc:
            m=dict(status="blocked_source_error",error=repr(exc))
        m.update(group=group);ledger.append(m)
        print(json.dumps(m,allow_nan=False),flush=True)
    occ=pd.concat(oc,ignore_index=True) if oc else pd.DataFrame(columns=["panel_id","species_id","cell_id"])
    rr=[]
    if len(cells) and len(occ):
        for panel in iter_po_panels(occ,cells,CONTROLS):
            rr.append(screen_one(panel,CONTROLS,"proxy"))
    if rr:
        result=finalize(rr)
        # No cell coordinates or exact observation positions in public outputs.
        result.to_csv(out/"species_proxy_screen.csv",index=False)
        candidates=int(result.get("replicated_directional_candidate",pd.Series(False,index=result.index)).eq(True).sum())
        blocked=result.loc[result.status.eq("blocked"),"reason"].value_counts().to_dict()
        tested=int(result.status.eq("tested").sum())
    else:
        candidates=tested=0;blocked={}
        pd.DataFrame(columns=["panel_id","species_id","status"]).to_csv(out/"species_proxy_screen.csv",index=False)
    summary=dict(status="real_join_proxy_not_fog_evidence",raster=paths[0].name,
        bounds=list(bounds),worldclim_sha256=h,worldclim="1970-2000 normals, 5 arcminute",
        year=YEAR,environment_cells=len(cells),
        joined_species=int(occ.species_id.nunique()),joined_species_panel_cells=len(occ),
        discovery_eligible=len(rr),tested=tested,proxy_candidates=candidates,
        blocked_species=blocked,groups=ledger,
        warning="Within-tile buffered east/west split; no interregional transfer. Model liquid exceedance is not observed fog. Coarse climate, habitat and effort confounding remain. Aggregate counts, not a DOI-backed full data download.")
    (out/"summary.json").write_text(json.dumps(summary,indent=2,allow_nan=False))
    print("PILOT_SUMMARY "+json.dumps(summary,allow_nan=False),flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--raster-root",required=True);p.add_argument("--out",required=True)
    a=p.parse_args();run(a.raster_root,a.out)
