"""Actual sPlotOpen survey non-detections and pre-survey observed fog support.
No exact plot locations, plot identifiers, or occurrence matrix exported.
"""
import argparse,concurrent.futures,hashlib,io,json,pathlib,tempfile,time,zipfile
import numpy as np
import pandas as pd
import requests
from kiri.splot_station_support import match_plots,split
from kiri.inverse_sdm import screen_one,validate_cells,MIN_CLASS_TRAIN,finalize
from scripts.splotopen_inventory import URL,REQUIRED
from scripts.global_visibility import session as weather_session,get,HISTORY
from scripts.global_fog_region_weather import one
from scripts.inverse_sdm_real_pilot import climate,session
from scripts.japan_inverse_environment import sample

INVENTORY_ZIP_SHA="adf2b5c90afbed2565b8d66776f79e31af5d0ccf45c8466c522b6f623311508b"
MEMBER_BYTES={"header":24975505,"species":149970090}
CONTINENTS=("Oceania","North America","Asia","Africa","South America")
CONTROLS=["temperature","precipitation","elevation","log_plot_area","lat","lon"]
CAP=500

def download_archive(root):
    p=root/"splot.zip";h=hashlib.sha256();n=0
    for attempt in range(4):
        h=hashlib.sha256();n=0
        try:
            with requests.get(URL,stream=True,timeout=(20,120)) as r:
                r.raise_for_status()
                with p.open("wb") as f:
                    for b in r.iter_content(1024*1024):
                        n+=len(b)
                        if n>300_000_000:raise ValueError("archive cap")
                        h.update(b);f.write(b)
            break
        except requests.RequestException:
            if attempt==3:raise
            time.sleep(10*(attempt+1))
    return p,h.hexdigest()

def archive(p):
    with zipfile.ZipFile(p) as z:
        hd=[a for a in z.namelist() if pathlib.PurePosixPath(a).name.startswith("sPlotOpen_header") and a.endswith(".txt")]
        dt=[a for a in z.namelist() if pathlib.PurePosixPath(a).name.startswith("sPlotOpen_DT") and a.endswith(".txt")]
        if len(hd)!=1 or len(dt)!=1:raise ValueError("ambiguous archive members")
        payload={}
        for key,name in (("header",hd[0]),("species",dt[0])):
            info=z.getinfo(name)
            if info.file_size!=MEMBER_BYTES[key]:
                raise ValueError("member size differs from prior inventory: "+key)
            digest=hashlib.sha256()
            with z.open(name) as f:
                for chunk in iter(lambda:f.read(1024*1024),b""):digest.update(chunk)
            payload[key]=dict(name=name,bytes=info.file_size,sha256=digest.hexdigest())
        with z.open(hd[0]) as f:h=pd.read_csv(f,sep="\t",encoding="utf-8-sig",low_memory=False,dtype={"PlotObservationID":str})
        with z.open(dt[0]) as f:
            x=pd.read_csv(f,sep="\t",encoding="utf-8-sig",low_memory=False,dtype={"PlotObservationID":str})
    if not (REQUIRED|{"Elevation","Continent"})<=set(h) or not {"PlotObservationID","Species"}<=set(x):
        raise ValueError("archive schema")
    if len(h)!=95104 or h.PlotObservationID.isna().any() or h.PlotObservationID.duplicated().any():
        raise ValueError("header count/keys")
    if x.PlotObservationID.isna().any() or not x.PlotObservationID.isin(h.PlotObservationID).all():
        raise ValueError("species plot keys")
    return h,x,payload

def eligible(h,continent):
    d=h.rename(columns={"PlotObservationID":"plot_id","Latitude":"lat","Longitude":"lon",
         "Location_uncertainty":"uncertainty","Releve_area":"area","Elevation":"elevation","Dataset":"dataset"}).copy()
    for k in ("lat","lon","uncertainty","area","elevation"):d[k]=pd.to_numeric(d[k],errors="coerce")
    d["year"]=pd.to_datetime(d.Date_of_recording,dayfirst=True,format="mixed",errors="coerce").dt.year
    q=d[d.Plant_recorded.astype(str).str.strip().str.casefold().eq("all vascular plants")&
        d.lat.between(-90,90)&d.lon.between(-180,180)&d.uncertainty.gt(0)&d.uncertainty.le(500)&
        d.area.gt(0)&d.year.between(2001,2015)&d.Continent.eq(continent)&d.dataset.notna()].copy()
    q["year"]=q.year.astype(int)
    return q

def history():
    h=pd.read_csv(io.StringIO(get(weather_session(),HISTORY).text),dtype=str)
    h["station"]=h.USAF.str.zfill(6)+h.WBAN.str.zfill(5)
    h=h.rename(columns={"LAT":"lat","LON":"lon","ELEV(M)":"elevation","BEGIN":"begin","END":"end"})
    for k in ("lat","lon","elevation","begin","end"):h[k]=pd.to_numeric(h[k],errors="coerce")
    h=h[h.lat.between(-90,90)&h.lon.between(-180,180)&h.elevation.between(-100,5000)&
        h.begin.le(20141231)&h.end.ge(19980101)].copy()
    bad=set()
    for st,g in h[h.station.duplicated(keep=False)].groupby("station"):
        if (g[["lat","lon","elevation"]].max()-g[["lat","lon","elevation"]].min()).gt([.02,.02,50]).any():
            bad.add(st)
    # Do not combine separate station history intervals into invented active spans.
    h=h[~h.station.isin(bad)].sort_values(["station","begin","end"],ascending=[True,True,False]).drop_duplicates("station")
    return h[["station","lat","lon","elevation","begin","end"]].reset_index(drop=True)

def run(continent,out,h,x,manifest):
    out=pathlib.Path(out);out.mkdir(parents=True,exist_ok=True)
    def finish(r):
        r.update(continent=continent,archive_sha256=manifest['archive_sha256'],payload_sha256={k:v['sha256'] for k,v in manifest['members'].items()},status=r.get("status","survey_support_audit"),
            warning="Station fog is historical visibility-labelled rate, four/day, not measured plot microclimate. All-vascular survey non-detection is not proof of true absence. Source-specific plot selection and accessibility remain. No confirmed species or causal inference.")
        (out/"summary.json").write_text(json.dumps(r,indent=2,allow_nan=False));print("SPLOT_PA "+json.dumps(r,allow_nan=False),flush=True)
    with tempfile.TemporaryDirectory() as tmp:
        p=pathlib.Path(tmp)
        d=eligible(h,continent)
        if d.empty:finish(dict(status="blocked_no_eligible_plots",eligible_plots=0));return
        hist=history()
        m=match_plots(d,hist)
        r=dict(eligible_plots=len(d),eligible_datasets=int(d.dataset.nunique()),species_table_rows=len(x),
            matched_geometry=int(m.status.eq("matched").sum()),geometry_blocks=m.loc[m.status.ne("matched"),"reason"].value_counts().to_dict())
        # Separate metadata-based 5km diagnostic; never choose radius on outcomes.
        r["within_5km_geometry"]=int((m.status.eq("matched")&m.get("distance",pd.Series(np.nan,index=m.index)).le(5000-d.uncertainty.to_numpy())).sum())
        print("SPLOT_GEOMETRY "+json.dumps(dict(continent=continent,**r),allow_nan=False),flush=True)
        if not r["matched_geometry"]:finish(dict(r,status="blocked_geometry"));return
        d=d.merge(m[m.status.eq("matched")],on="plot_id",validate="one_to_one")
        d=split(d);d=d[d.buffer_ok].copy()
        r.update(buffered_plots=len(d),buffered_stations=int(d.station.nunique()))
        pairs=sorted({(a.station,y) for a in d.itertuples() for y in range(a.year-3,a.year)})
        r["planned_station_years"]=len(pairs)
        if not pairs:finish(dict(r,status="blocked_buffer"));return
        if len(pairs)>CAP:finish(dict(r,status="blocked_station_year_cap"));return
        lookup={a.station:a for a in hist[hist.station.isin(d.station)].itertuples(index=False)}
        with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
            a=list(ex.map(lambda k:one(lookup[k[0]],k[1]),pairs))
        q=pd.DataFrame(a);q.to_csv(out/"station_year_ledger.csv",index=False)
        rates={(a.station,int(a.year)):a for a in q.itertuples(index=False)}
        fog=[];cover=[]
        for a in d.itertuples():
            v=[rates[(a.station,y)] for y in range(a.year-3,a.year)]
            ok=all(z.status=="supported" for z in v)
            fog.append(float(np.mean([z.rate for z in v])) if ok else np.nan)
            cover.append(float(min(z.coverage for z in v)) if ok else np.nan)
        d["fog"]=fog;d["coverage"]=cover
        d=d[d.fog.notna()].copy()
        r.update(downloaded_station_years=int(q.downloaded.sum()),supported_station_years=int(q.status.eq("supported").sum()),
            explicit_supported_station_years=int(q.explicit_rate.notna().sum()),fog_matched_plots=len(d),fog_matched_stations=int(d.station.nunique()))
        print("SPLOT_WEATHER_SUPPORT "+json.dumps(dict(continent=continent,**r),allow_nan=False),flush=True)
        if d.empty:finish(dict(r,status="blocked_historical_weather"));return
        climate(session(),p)
        for name,k in (("temperature",1),("precipitation",12)):d[name]=sample(p/f"wc2.1_5m_bio_{k}.tif",d)
    d["log_plot_area"]=np.log(d.area)
    d=d[np.isfinite(d[CONTROLS+["fog","coverage"]]).all(axis=1)&d.temperature.between(-90,65)&d.precipitation.between(0,20000)].copy()
    # A plot must have a nonempty and completely named species list. Mixed rank
    # and imperfect detection remain limitations; no invented absences outside surveys.
    x=x[x.PlotObservationID.isin(d.plot_id)].copy()
    bad=set(x.loc[x.Species.isna()|x.Species.astype(str).str.strip().eq(""),"PlotObservationID"])
    x=x[~x.PlotObservationID.isin(bad)].copy()
    x["sp"]=x.Species.astype(str).str.strip()
    d=d[d.plot_id.isin(x.PlotObservationID)].copy()
    # One representative survey per source x weather station; select by shortest
    # distance, highest coordinate precision, then ID, independent of species composition.
    d=d.sort_values(["distance","uncertainty","plot_id"]).drop_duplicates(["dataset","station"])
    x=x[x.PlotObservationID.isin(d.plot_id)][["PlotObservationID","sp"]].drop_duplicates()
    r.update(analysis_plots=len(d),analysis_stations=int(d.station.nunique()),analysis_species=int(x.sp.nunique()))
    results=[];panels=[]
    for ds,g in d.groupby("dataset",sort=True):
        g=g.copy();g["cell_id"]=g.plot_id;g["panel_id"]=str(ds);g["mode"]="PA"
        validate_cells(g,CONTROLS)
        disc=g[g.split.eq("discovery")]
        occ=x[x.PlotObservationID.isin(g.plot_id)]
        counts=occ[occ.PlotObservationID.isin(disc.plot_id)].groupby("sp").PlotObservationID.nunique()
        candidates=sorted(counts.index[(counts>=MIN_CLASS_TRAIN)&(len(disc)-counts>=MIN_CLASS_TRAIN)])
        rr=[]
        for sp in candidates:
            pos=occ.loc[occ.sp.eq(sp),"PlotObservationID"]
            t=g.assign(species_id=sp,y=g.plot_id.isin(pos).astype(int))
            rr.append(screen_one(t,CONTROLS,"proxy",independent_blocks=False))
        results.extend(rr)
        panels.append(dict(dataset=str(ds),plots=len(g),discovery=len(disc),validation=int(g.split.eq("validation").sum()),
            discovery_blocks=int(disc.block.nunique()),validation_blocks=int(g.loc[g.split.eq("validation"),"block"].nunique()),
            species=int(occ.sp.nunique()),eligible=len(candidates),tested=sum(z["status"]=="tested" for z in rr)))
    z=finalize(results,False) if results else pd.DataFrame(columns=["panel_id","species_id","status","multiplicity_confirmed"])
    z.to_csv(out/"plant_pa_screen.csv",index=False)
    r.update(panels=panels,eligible_species_panels=len(z),tested=int(z.status.eq("tested").sum()),
        candidates=int(z.get("replicated_directional_candidate",pd.Series(dtype=bool)).eq(True).sum()),confirmed=0)
    finish(r)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--continent",choices=(*CONTINENTS,"all"),default="all");p.add_argument("--out",required=True);a=p.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        source,digest=download_archive(pathlib.Path(tmp))
        h,x,payload=archive(source)
        eligible_counts={k:len(eligible(h,k)) for k in CONTINENTS}
        manifest=dict(source=URL,archive_sha256=digest,prior_inventory_zip_sha256=INVENTORY_ZIP_SHA,
            same_zip_as_inventory=digest==INVENTORY_ZIP_SHA,members=payload,header_rows=len(h),
            species_rows=len(x),eligible_counts=eligible_counts,
            limitation="Earlier inventory did not record member hashes; exact prior payload identity is not established. New member hashes pin this acquisition.")
        out=pathlib.Path(a.out);out.mkdir(parents=True,exist_ok=True)
        (out/"archive_manifest.json").write_text(json.dumps(manifest,indent=2,allow_nan=False))
        print("SPLOT_PAYLOAD "+json.dumps(manifest,allow_nan=False),flush=True)
        if sum(eligible_counts.values())!=7442:
            raise ValueError("frozen eligible plot denominator differs")
        for continent in CONTINENTS if a.continent=="all" else (a.continent,):
            run(continent,out/continent,h,x,manifest)
