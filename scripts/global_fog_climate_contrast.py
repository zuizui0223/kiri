"""V0.12: test if climate-matched stations differ reproducibly in fog."""
import argparse,json,pathlib,tempfile,zipfile
import numpy as np
import pandas as pd
from kiri.global_fog_regions import REGIONS
from kiri.fog_climate_contrast import pairs,evaluate,summary,YEARS
from scripts.inverse_sdm_real_pilot import climate,session
from scripts.japan_inverse_environment import sample

def run(root,out):
    root=pathlib.Path(root);out=pathlib.Path(out);out.mkdir(parents=True,exist_ok=True)
    rows=[]
    for region in REGIONS:
        p=root/("global-fog-weather-v010-"+region)/"stations.csv"
        q=pd.read_csv(p,dtype={"station":str})
        q["study_region"]=region;rows.append(q)
    d=pd.concat(rows,ignore_index=True)
    if len(d)!=580 or d.duplicated(["study_region","station"]).any() or d.station.duplicated().any():
        raise ValueError("frozen six-region station roster mismatch")
    d=d[d[YEARS].notna().all(axis=1)].copy()
    if len(d)!=221 or not d[YEARS].apply(lambda x:x.between(0,1)).all(axis=None):
        raise ValueError("frozen complete 4-year support mismatch")
    with tempfile.TemporaryDirectory() as tmp:
        p=pathlib.Path(tmp);ch=climate(session(),p)
        with zipfile.ZipFile(p/"worldclim.zip") as z:
            for k in (15,17):
                name=f"wc2.1_5m_bio_{k}.tif"
                m=[x for x in z.namelist() if pathlib.PurePosixPath(x).name==name]
                if len(m)!=1:raise ValueError("WorldClim archive member")
                (p/name).write_bytes(z.read(m[0]))
        for name,k in (("temperature",1),("precipitation",12),("precip_seasonality",15),("precip_driest_quarter",17)):
            d[name]=sample(p/f"wc2.1_5m_bio_{k}.tif",d)
    d=d[d.temperature.between(-90,65)&d.precipitation.between(0,20000)&d.elevation.between(-100,5000)].copy()
    d.loc[~d.precip_seasonality.between(0,1000),"precip_seasonality"]=np.nan
    d.loc[~d.precip_driest_quarter.between(0,10000),"precip_driest_quarter"]=np.nan
    rr=[]
    for seasonal,label in [(False,"annual_climate"),(True,"annual_plus_seasonality")]:
        p=pairs(d,seasonal);q=evaluate(d,p)
        q.to_csv(out/(label+"_pairs.csv"),index=False)
        r=dict(analysis=label,pooled=summary(q),
            regions={k:summary(q[q.study_region.eq(k)]) for k in REGIONS})
        rr.append(r);print("CLIMATE_CONTRAST "+json.dumps(r,allow_nan=False),flush=True)
    r=dict(status="observed_station_fog_contrast_not_ecological_response",
        source_run=49015422983,complete_four_year_stations=221,climate_supported=len(d),
        worldclim_sha256=ch,analyses=rr,
        warning="Disjoint climate-matched station pairs, 2021–22 orientation, 2023–24 validation. Historical visibility label rate, not all-hour fog or calibrated plot exposure. Matching not causal; seasonality, humidity, wind, terrain, reporting and other covariates may differ. Descriptive, no p-values or global representativeness.")
    (out/"summary.json").write_text(json.dumps(r,indent=2,allow_nan=False))
    print("CLIMATE_SUMMARY "+json.dumps(r,allow_nan=False),flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--weather",required=True);p.add_argument("--out",required=True);a=p.parse_args();run(a.weather,a.out)
