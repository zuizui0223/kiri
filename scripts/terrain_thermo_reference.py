"""Join real 2023 ISD TMP/DEW to exact V0.13 native model profile rows.
Weather quantities are new outcomes, not used to select sites or times."""
import argparse,concurrent.futures,io,json,pathlib
import numpy as np
import pandas as pd
from scripts.global_visibility import BASE,session,get,QC
from kiri.terrain_thermo import candidates,es_water

def temp(raw):
    a=str(raw).split(",")
    if len(a)<2 or a[1] not in QC:return np.nan
    try:t=int(a[0])/10+273.15
    except (ValueError,TypeError):return np.nan
    return t if 193.15<=t<=333.15 else np.nan

def read_profiles(root):
    files=sorted(pathlib.Path(root).rglob("station_profile_pairs.csv.gz"))
    if len(files)!=4:raise ValueError("four pinned shards required")
    d=pd.concat([pd.read_csv(p,dtype={"STATION":str}) for p in files],ignore_index=True)
    for k in ("slot","time"):d[k]=pd.to_datetime(d[k],utc=True,errors="raise")
    if d.duplicated(["STATION","slot"]).any() or not d.slot.dt.year.eq(2023).all():raise ValueError("unexpected keys/year")
    return d
def fetch_group(key,q):
    if not str(key).startswith("2023/"):raise ValueError("wrong source year")
    r=get(session(),BASE+"/"+key)
    a=pd.read_csv(io.BytesIO(r.content),dtype=str,low_memory=False)
    if not {"STATION","DATE","TMP","DEW","REPORT_TYPE"}<=set(a):raise ValueError("missing station weather fields")
    a=a[a.REPORT_TYPE.isin(["FM-12","FM-15"])].copy()
    a["time"]=pd.to_datetime(a.DATE,utc=True,errors="coerce")
    a=a[a.time.isin(q.time)].copy()
    a["obs_t_K"]=a.TMP.map(temp);a["obs_td_K"]=a.DEW.map(temp)
    a=a[["STATION","time","REPORT_TYPE","obs_t_K","obs_td_K"]].drop_duplicates()
    conflicts=a.groupby(["STATION","time","REPORT_TYPE"])[["obs_t_K","obs_td_K"]].transform("nunique").gt(1).any(axis=1)
    a=a[~conflicts].sort_values(["obs_t_K","obs_td_K"],na_position="last").drop_duplicates(["STATION","time","REPORT_TYPE"])
    out=q.merge(a,on=["STATION","time","REPORT_TYPE"],how="left",validate="many_to_one")
    return out,dict(key=key,status="ok",rows=len(q),t=int(out.obs_t_K.notna().sum()),td=int(out.obs_td_K.notna().sum()))

def score(y,p):
    d=p-y
    return dict(n=len(d),bias=float(np.mean(d)) if len(d) else None,
      mae=float(np.mean(abs(d))) if len(d) else None,rmse=float(np.sqrt(np.mean(d*d))) if len(d) else None)
def run(root,out):
    out=pathlib.Path(out);out.mkdir(parents=True,exist_ok=True)
    d=read_profiles(root);frames=[];ledger=[]
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
        tasks={ex.submit(fetch_group,key,q):key for key,q in d.groupby("source_key")}
        for fut in concurrent.futures.as_completed(tasks):
            key=tasks[fut]
            try:q,r=fut.result();frames.append(q)
            except Exception as e:r=dict(key=key,status="failed",error=repr(e))
            ledger.append(r);print(json.dumps(r),flush=True)
    (out/"ledger.json").write_text(json.dumps(ledger,indent=2))
    if not frames:raise RuntimeError("no thermodynamic observations")
    d=pd.concat(frames,ignore_index=True)
    d=d[d.era5_profile_ok.eq(True)&d.obs_t_K.notna()&d.obs_td_K.notna()].copy()
    d=d[d.obs_td_K<=d.obs_t_K+0.5].copy()
    d["obs_depression_K"]=d.obs_t_K-d.obs_td_K
    d["obs_rh_water"]=es_water(d.obs_td_K)/es_water(d.obs_t_K)
    d["dz_m"]=2-d.era5_lowest_height_offset_m
    d["local_solar_hour"]=(d.slot.dt.hour+d.LONGITUDE/15)%24
    d=d[abs(d.dz_m)<=500].copy()
    pred=candidates(d.era5_lowest_temperature_K,d.era5_lowest_rh_water,d.dz_m)
    for name,v in pred.items():
        for k,x in v.items():d[name+"_"+k]=x
    d=d.dropna(subset=[name+"_"+k for name in pred for k in ("t_K","td_K","depression_K","rh_water")])
    groups={"all":np.ones(len(d),bool),"below_lowest_center":d.dz_m.lt(-30).to_numpy(),
         "near_center":d.dz_m.between(-30,30).to_numpy(),"above_lowest_center":d.dz_m.gt(30).to_numpy(),
         "below_center_100m":d.dz_m.lt(-100).to_numpy(),"high_elevation":d.ELEVATION.ge(500).to_numpy(),
         "approx_local_night":((d.local_solar_hour<6)|(d.local_solar_hour>=18)).to_numpy()}
    report=dict(status="external_thermodynamic_sensitivity_not_fog_probability",rows=len(d),sites=int(d.STATION.nunique()),
      source_year=2023,successful_files=sum(x["status"]=="ok" for x in ledger),attempted_files=len(ledger),
      max_abs_height_adjustment_m=500,groups={})
    for g,mask in groups.items():
        q=d.loc[mask];report["groups"][g]={"n":len(q),"sites":int(q.STATION.nunique()),"fog_labels":int((q.fog==1).sum()),"models":{}}
        for name in pred:
            report["groups"][g]["models"][name]={k:score(q["obs_"+k].to_numpy(),q[name+"_"+k].to_numpy())
                 for k in ("t_K","td_K","depression_K","rh_water")}
    d.to_csv(out/"paired_thermodynamics.csv.gz",index=False)
    (out/"summary.json").write_text(json.dumps(report,indent=2,allow_nan=False));print(json.dumps(report,indent=2))
    if len(d)<100 or d.STATION.nunique()<10:raise RuntimeError("insufficient independent temperature/dewpoint support")
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--profiles",required=True);p.add_argument("--out",required=True);a=p.parse_args();run(a.profiles,a.out)
