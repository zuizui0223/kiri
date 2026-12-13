"""Official 2026 EIDC release, bounded acquisition and schema audit."""
import argparse,hashlib,io,json,pathlib,tempfile,zipfile
import numpy as np
import pandas as pd
from kiri.poms_inventory import inventory
from kiri.fog_observation_support import validate_ledger
from scripts.uk_standardized_survey_inventory import acquire,session

UID="5841bfae-471b-498c-af89-c30e5140d6c5"
URL="https://data-package.ceh.ac.uk/data/"+UID+".zip"
ATTR="The UK Pollinator Monitoring Scheme (UK PoMS) is a partnership funded jointly by the UK Centre for Ecology & Hydrology (UKCEH) and Joint Nature Conservation Committee (JNCC) (through funding from the Department for Environment, Food & Rural Affairs, Scottish Government, Welsh Government and Department of Agriculture, Environment and Rural Affairs for Northern Ireland)."

def run(weather,historical,original,out):
    out=pathlib.Path(out);out.mkdir(parents=True,exist_ok=True)
    report=dict(status="blocked_source_or_schema",doi="10.5285/"+UID,attribution=ATTR,
        warning="PoMS official OGL public archive only. No bypass of authentication. Source/schema support and optimistic geometry only, no effect fit, no zero imputation, no survey coordinates or individual records exported. Entire monad and nearest ambiguity constraints but no terrain check; recent station roster and archived same-year fog availability are not a historical network or measured trap exposure.")
    with tempfile.TemporaryDirectory() as tmp:
        path=pathlib.Path(tmp)/"poms.zip"
        try:
            report["archive"]=acquire(session(),URL,path,100_000_000)
            tables={};members=[]
            with zipfile.ZipFile(path) as z:
                if sum(x.file_size for x in z.infolist())>400_000_000:raise ValueError("expanded archive cap")
                for info in z.infolist():
                    if info.is_dir():continue
                    name=pathlib.PurePosixPath(info.filename).name
                    raw=z.read(info)
                    members.append(dict(file=name,bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest()))
                    if name.lower().endswith(".csv"):
                        if name in tables:raise ValueError("duplicate CSV basename")
                        try:d=pd.read_csv(io.BytesIO(raw),dtype=str,encoding="utf-8-sig",low_memory=False)
                        except UnicodeDecodeError:d=pd.read_csv(io.BytesIO(raw),dtype=str,encoding="cp1252",low_memory=False)
                        tables[name]=d
            report["members"]=members
            if not tables:raise ValueError("no CSV tables")
            print("POMS_SOURCE "+json.dumps(dict(archive=report["archive"],members=members),allow_nan=False),flush=True)
        except Exception as ex:
            report["reason"]=repr(ex)[:600]
        else:
            read=lambda p:pd.read_csv(p,dtype={"station":str})
            w=read(pathlib.Path(weather)/"expanded_weather_stations.csv")
            f=validate_ledger(pd.concat([read(pathlib.Path(weather)/"additional_station_years.csv"),read(pathlib.Path(original)/"station_year_ledger.csv"),read(pathlib.Path(historical)/"historical_station_year_ledger.csv")],ignore_index=True))
            report.update(inventory(tables,w,f[f.year.between(2017,2023)]))
    (out/"summary.json").write_text(json.dumps(report,indent=2,allow_nan=False))
    print("POMS_SUMMARY "+json.dumps(report,allow_nan=False),flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("weather","historical","original","out"):p.add_argument("--"+k,required=True)
    a=p.parse_args();run(a.weather,a.historical,a.original,a.out)
