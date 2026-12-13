"""V0.44 exact public release and documented sample/occurrence audit."""
import argparse,hashlib,io,json,pathlib,tempfile,zipfile
import pandas as pd
from kiri.poms_count_support import prepare,geometry
from kiri.fog_observation_support import validate_ledger
from scripts.uk_poms_inventory import MEMBER_SHA,URL,UID,protocol_text
from scripts.uk_standardized_survey_inventory import acquire,session

def run(weather,historical,original,prior,out):
    out=pathlib.Path(out);out.mkdir(parents=True,exist_ok=True)
    old=json.loads((pathlib.Path(prior)/"summary.json").read_text())
    if old["status"]!="source_and_optimistic_geometry_inventory":raise ValueError("V0.43 source status")
    with tempfile.TemporaryDirectory() as tmp:
        path=pathlib.Path(tmp)/"poms.zip"
        archive=acquire(session(),URL,path,100_000_000)
        tables={};doc=None
        with zipfile.ZipFile(path) as z:
            if sum(x.file_size for x in z.infolist())>400_000_000:raise ValueError("expanded archive cap")
            for name,digest in MEMBER_SHA.items():
                members=[x for x in z.namelist() if pathlib.PurePosixPath(x).name==name]
                if len(members)!=1:raise ValueError("member roster")
                raw=z.read(members[0])
                if hashlib.sha256(raw).hexdigest()!=digest:raise ValueError("pinned member drift")
                if name.endswith(".csv"):
                    key=name.split("_")[-1].split(".")[0]
                    try:t=pd.read_csv(io.BytesIO(raw),dtype=str,encoding="utf-8-sig",low_memory=False)
                    except UnicodeDecodeError:t=pd.read_csv(io.BytesIO(raw),dtype=str,encoding="cp1252",low_memory=False)
                    tables[key]=t
                else:doc=protocol_text(raw)
        if doc is None or len(doc)!=324 or [len(tables[k]) for k in ("samples","insects","flowers")]!=[7050,24175,12858]:
            raise ValueError("pinned protocol/table denominators")
        ack=doc.index("The following acknowledgement is required for use of this dataset:")
        attribution=" ".join(doc[ack+1:ack+3])
        s,summary=prepare(tables["samples"],tables["insects"],tables["flowers"])
        print("POMS_COUNTS "+json.dumps(summary,allow_nan=False),flush=True)
        read=lambda p:pd.read_csv(p,dtype={"station":str})
        w=read(pathlib.Path(weather)/"expanded_weather_stations.csv")
        f=validate_ledger(pd.concat([read(pathlib.Path(weather)/"additional_station_years.csv"),
            read(pathlib.Path(original)/"station_year_ledger.csv"),read(pathlib.Path(historical)/"historical_station_year_ledger.csv")],ignore_index=True))
        panels=geometry(s,w,f[f.year.between(2017,2023)],old["geometry"])
        for r in panels:print("POMS_COUNT_SUPPORT "+json.dumps(r,allow_nan=False),flush=True)
    report=dict(status="documented_count_and_capacity_audit_no_effect_fit",doi="10.5285/"+UID,
        source_run=49177401273,archive=archive,member_sha256=MEMBER_SHA,attribution=attribution,counts=summary,panels=panels,
        warning="Exact identified-label capture counts only, not occupancy or total true focal abundance. Zero label count permitted only in reconciled group ledger with nonblank aggregated labels. Unlinked flower records excluded with source denominator and year audit; no flower-row absence converted to zero. Five-to-seven-hour undisturbed sample criterion for support audit only. Geometry-only panels are pre-weather ceilings, not exposure-supported data. Visit counts combine same-day traps but remain correlated within stations and years. Existing station roster and geometry ceiling omit terrain; no new matching, causal inference, model fit or raw sample data.")
    (out/"summary.json").write_text(json.dumps(report,indent=2,allow_nan=False))
    print("POMS_COUNT_SUMMARY "+json.dumps({k:v for k,v in report.items() if k!="panels"},allow_nan=False),flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("weather","historical","original","prior","out"):p.add_argument("--"+k,required=True)
    a=p.parse_args();run(a.weather,a.historical,a.original,a.prior,a.out)
