"""Read official archive metadata only; never fabricate surveyed absence."""
import argparse,hashlib,io,json,pathlib,tempfile,zipfile
import pandas as pd
import numpy as np
import requests

URL="https://idata.idiv.de/ddm/Data/DownloadZip/3474?version=5047"
REQUIRED={"PlotObservationID","Plant_recorded","Latitude","Longitude","Location_uncertainty","Releve_area","Date_of_recording","Dataset"}

def run(out):
    out=pathlib.Path(out);out.mkdir(parents=True,exist_ok=True)
    r=dict(source=URL,data_doi="10.25829/idiv.3474-40-3292",status="blocked")
    try:
        with tempfile.TemporaryDirectory() as tmp:
            p=pathlib.Path(tmp)/"splot.zip"
            h=hashlib.sha256();size=0
            with requests.get(URL,stream=True,timeout=(20,120),headers={"User-Agent":"kiri-research-splot-audit/0.1"}) as res:
                res.raise_for_status()
                with p.open("wb") as f:
                    for b in res.iter_content(1024*1024):
                        size+=len(b)
                        if size>300_000_000:raise ValueError("archive exceeds 300MB pilot cap")
                        h.update(b);f.write(b)
            r.update(bytes=size,sha256=h.hexdigest())
            with zipfile.ZipFile(p) as z:
                members=z.infolist()
                r["members"]=[{"name":x.filename,"bytes":x.file_size} for x in members]
                if sum(x.file_size for x in members)>2_000_000_000:raise ValueError("expanded archive too large")
                cand=[x for x in members if "header" in pathlib.PurePosixPath(x.filename).name.lower()
                    and x.filename.lower().endswith((".csv",".txt",".tsv")) and x.file_size<300_000_000]
                d=None
                for x in cand:
                    b=z.read(x)
                    for enc in ("utf-8-sig","latin1"):
                        for sep in (",","\t",";"):
                            try:
                                q=pd.read_csv(io.BytesIO(b),sep=sep,encoding=enc,low_memory=False)
                                if REQUIRED<=set(q):d=q;break
                            except (UnicodeDecodeError,pd.errors.ParserError):pass
                        if d is not None:break
                    if d is not None:break
                if d is None:
                    r.update(status="archive_inventory_only",reason="header format not recognized; inspect archive before parsing")
                else:
                    if d.PlotObservationID.isna().any() or d.PlotObservationID.duplicated().any():
                        raise ValueError("plot ID missing or duplicated")
                    a=d.Plant_recorded.astype(str).str.strip().str.casefold().eq("all vascular plants")
                    lat=pd.to_numeric(d.Latitude,errors="coerce");lon=pd.to_numeric(d.Longitude,errors="coerce")
                    unc=pd.to_numeric(d.Location_uncertainty,errors="coerce");area=pd.to_numeric(d.Releve_area,errors="coerce")
                    good=a&lat.between(-90,90)&lon.between(-180,180)&unc.gt(0)&unc.le(500)&area.gt(0)
                    dt=pd.to_datetime(d.Date_of_recording,dayfirst=True,format="mixed",errors="coerce")
                    r.update(status="plot_header_audited",plots=len(d),all_vascular=int(a.sum()),
                        all_vascular_location_area_support=int(good.sum()),
                        dated_supported_plots=int((good&dt.notna()).sum()),
                        year_2001_2015_supported=int((good&dt.dt.year.between(2001,2015)).sum()),
                        supported_datasets=int(d.loc[good,"Dataset"].nunique()),
                        plant_protocol_counts={str(k):int(v) for k,v in d.Plant_recorded.value_counts(dropna=False).items()},
                        continents={str(k):int(v) for k,v in d.loc[good,"Continent"].value_counts().items()} if "Continent" in d else {})
    except Exception as e:
        r.update(status="blocked",reason=repr(e))
    r["warning"]="Header eligibility only. No plant absences constructed, no matched fog exposure or species response analysis. Surveys predate 2019–25; historical exposure matching required."
    (out/"summary.json").write_text(json.dumps(r,indent=2,allow_nan=False))
    print("SPLOT_SUMMARY "+json.dumps(r,allow_nan=False),flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--out",required=True);a=p.parse_args();run(a.out)
