"""V0.70 use synchronous full-year reports to recover climate-matched capacity."""
import argparse,json,pathlib
import numpy as np
import pandas as pd
from kiri.synchronous_fog_contrasts import measure,calibrate,decision,LEVELS,HOURS
from kiri.climate_fog_pair_capacity import pair_geometry,fit_scales,mask_caliper,capacity,CALIPERS
from kiri.calendar_rank_resolution import decision_summary
from kiri.temporal_exposure import rho
from scripts.climate_fog_pair_capacity import read_sites
from scripts.fresh_onset_transfer import read_plan

def lattice(root,pattern,year,sites,expected):
    files=sorted(pathlib.Path(root).rglob(pattern))
    if len(files)!=4:raise ValueError("four archive shards")
    d=pd.concat([pd.read_csv(p,usecols=["STATION","slot","time","fog"],dtype={"STATION":str}) for p in files],ignore_index=True)
    for k in ("slot","time"):d[k]=pd.to_datetime(d[k],utc=True,errors="raise")
    if d.duplicated(["STATION","slot"]).any() or not d.slot.dt.year.eq(year).all() or set(d.STATION)-set(sites.STATION):raise ValueError("archive identity")
    if (int(d.fog.notna().sum()),int(d.fog.eq(1).sum()))!=expected or not d.fog.dropna().isin([0,1]).all():raise ValueError("label counts")
    first=pd.Timestamp(year=year,month=1,day=1,tz="UTC")
    index={s:i for i,s in enumerate(sites.STATION)}
    x=d.STATION.map(index).to_numpy(int)
    h=(d.slot-first).dt.total_seconds().to_numpy()/3600
    if not np.equal(h,h.astype(int)).all() or ((h<0)|(h>=HOURS)).any():raise ValueError("hour grid")
    y=np.full((len(sites),HOURS),np.nan);t=y.copy()
    y[x,h.astype(int)]=d.fog.to_numpy(float)
    t[x,h.astype(int)]=(d.time-first).dt.total_seconds().to_numpy()/60
    return y,t

def source_geometry(q):
    i,j=np.triu_indices(len(q),1)
    lat=np.deg2rad(q.LATITUDE.to_numpy(float));lon=np.deg2rad(q.LONGITUDE.to_numpy(float))
    a=np.sin((lat[i]-lat[j])/2)**2+np.cos(lat[i])*np.cos(lat[j])*np.sin((lon[i]-lon[j])/2)**2
    km=6371.0088*2*np.arcsin(np.sqrt(np.clip(a,0,1)))
    h=abs(q.ELEVATION.to_numpy()[i]-q.ELEVATION.to_numpy()[j])
    m=(km<=1500)&(km>=4)&(h<=500)&(q.block.to_numpy()[i]!=q.block.to_numpy()[j])
    return dict(i=i,j=j,km=km,height=h),m

def measure_pairs(s,y,t,g,mask,phase,min_days):
    rows=[]
    ids=s.STATION.to_numpy();blocks=s.block.to_numpy(str)
    for k in np.flatnonzero(mask):
        i,j=g["i"][k],g["j"][k]
        a,b=measure(y[i],t[i],y[j],t[j],phase,min_days)
        rows.append(dict(edge=int(k),station_a=ids[i],station_b=ids[j],block_a=blocks[i],block_b=blocks[j],
            **{"sample_"+x:v for x,v in a.items()},**{"reference_"+x:v for x,v in b.items()}))
    return pd.DataFrame(rows)

def sign(v):
    v=np.asarray(v,float)
    return np.where(v>1e-12,1,np.where(v< -1e-12,-1,0))

def evaluate_table(q,mode):
    # Keep the full selection denominator. Reference failures are not
    # reclassified as ties or used to rematch.
    s=q[q.reference_gate].copy()
    r=dict(selected=len(q),reference_evaluable=len(s),reference_unavailable=len(q)-len(s),
      reference_positive_absolute_ge005=int(s.reference_delta.abs().ge(.005).sum()))
    if len(s):
        a=s["order_"+mode].to_numpy(int);b=sign(s.reference_delta)
        r["reference_order"]=decision_summary(a,b)
        r["median_abs_sample_delta"]=float(s.sample_delta.abs().median())
        r["median_abs_reference_delta"]=float(s.reference_delta.abs().median())
        r["signed_gap_rho"]=rho(s.sample_delta,s.reference_delta)
        r["mse"]=float(np.mean((s.sample_delta-s.reference_delta)**2))
    return r

def target_audit(s,g,q,cal):
    r={};all_selected=[]
    n=len(g["i"])
    q=q.copy()
    # All unsupported contrasts may be stored as object/None columns.
    for k in ("sample_delta","sample_scale","reference_delta","reference_scale"):
        q[k]=pd.to_numeric(q[k],errors="raise").astype(float)
    q["order_point"]=sign(q.sample_delta)
    # Fixed absolute-gap rule is a descriptive comparator only.
    q["order_gap005"]=np.where(q.sample_delta.abs().ge(.005),q.order_point,0)
    for l in LEVELS:
        if cal["gate"]:
            q["order_cal"+str(int(100*l))]=decision(q.sample_delta,q.sample_scale,cal["quantiles"][str(l)])
    for name,spec in CALIPERS.items():
        geom=mask_caliper(g,spec)
        cap0,_=capacity(len(s),g,geom)
        x=q[geom[q.edge.to_numpy(int)]].copy()
        v=x[x.sample_gate]
        w=v[v.reference_gate]
        m=np.zeros(n,bool);m[v.edge.to_numpy(int)]=True
        cap1,idx=capacity(len(s),g,m)
        # Joint eligibility used for an audit count, never selection.
        m2=np.zeros(n,bool);m2[w.edge.to_numpy(int)]=True
        cap2,_=capacity(len(s),g,m2)
        rr=dict(metadata_capacity=cap0,discovery_support_capacity=cap1,
            both_halves_support_capacity=cap2,all_candidate_pairs=len(x),
            sample_eligible=len(v),reference_eligible_among_sample=len(w),
            sample_min_days_median=float(x.sample_min_days.median()) if len(x) else None,
            reference_min_days_median=float(x.reference_min_days.median()) if len(x) else None,
            methods={})
        for mode in ["point","gap005"]+["cal"+str(int(l*100)) for l in LEVELS if cal["gate"]]:
            eligible=v[v["order_"+mode].ne(0)].copy()
            m=np.zeros(n,bool);m[eligible.edge.to_numpy(int)]=True
            cap,chosen=capacity(len(s),g,m)
            a=eligible.set_index("edge").loc[chosen].reset_index()
            rr["methods"][mode]=dict(capacity=cap,
              all_decisions=evaluate_table(eligible,mode),
              disjoint_matching=evaluate_table(a,mode))
            all_selected.append(a.assign(caliper=name,method=mode))
        r[name]=rr
    return r,all_selected

def run(source_plan,source,climate,annual,plan,out):
    out=pathlib.Path(out);out.mkdir(parents=True,exist_ok=True)
    a=pd.read_csv(pathlib.Path(source_plan)/"station_plan.csv",dtype={"id":str,"block":str})
    a=a.rename(columns={"id":"STATION","LAT":"LATITUDE","LON":"LONGITUDE","elevation_m":"ELEVATION"}).sort_values("STATION").reset_index(drop=True)
    s=read_sites(climate);p,_,_=read_plan(plan)
    if len(a)!=240 or a.STATION.duplicated().any() or len(s)!=412 or set(s.STATION)!=set(p.id) or set(a.STATION)&set(s.STATION):
        raise ValueError("frozen plan identity")
    # Exact 2017 metadata replay.
    chk=s.merge(p.rename(columns={"id":"STATION","LAT":"LATITUDE","LON":"LONGITUDE","ELEV(M)":"ELEVATION"}),on="STATION",validate="one_to_one",suffixes=("","_p"))
    for k in ("LATITUDE","LONGITUDE","ELEVATION"):
        if not np.allclose(chk[k],chk[k+"_p"],rtol=0,atol=1e-9):raise ValueError("metadata drift")
    if not chk.block.astype(str).eq(chk.block_p.astype(str)).all():raise ValueError("block drift")
    y,t=lattice(source,"hourly.csv.gz",2021,a,(1152639,9018))
    u,v=lattice(annual,"annual_reports.csv.gz",2017,s,(1184365,11085))
    g0,m0=source_geometry(a);g=pair_geometry(s,fit_scales(s))
    m=mask_caliper(g,CALIPERS["expanded"])
    if int(m.sum())!=779:raise ValueError("V0.69 expanded graph drift")
    report=dict(status="synchronous_matched_report_contrast_capacity",source_runs=[48977944829,49066003702,49060015645,49068361532],
        source_geometry_pairs=int(m0.sum()),target_geometry_pairs=int(m.sum()),scenarios={})
    raw=[];chosen=[]
    for minimum in (5,3):
        # Separate source calibration for each fixed support gate.
        q0=measure_pairs(a,y,t,g0,m0,0,minimum)
        cal=calibrate(q0)
        report["scenarios"][str(minimum)]={"calibration":cal,"source_sample_eligible":int(q0.sample_gate.sum()),"target":{}}
        q0.to_csv(out/f"source_pair_statistics_min{minimum}.csv.gz",index=False)
        for phase in (0,2):
            q=measure_pairs(s,u,v,g,m,phase,minimum)
            r,sel=target_audit(s,g,q,cal)
            report["scenarios"][str(minimum)]["target"][str(phase)]=r
            raw.append(q.assign(min_days=minimum,phase=phase))
            chosen.extend(z.assign(min_days=minimum,phase=phase) for z in sel)
    pd.concat(raw,ignore_index=True).to_csv(out/"target_pair_statistics.csv.gz",index=False)
    if chosen:pd.concat(chosen,ignore_index=True).to_csv(out/"matched_pair_selection.csv.gz",index=False)
    report["warning"]="Reused annual 2021 regional and 2017 global archives. Full-year matched report contrast, NOT annual physical fog frequency. Two sites known at identical nominal hour, actual times <=20 min apart; average signed fog difference within each day x 6h bin, then month-bin means weighted by month length and equal 6h bins. Both halves use all48 strata with >=5 distinct matched days per stratum (3-day sensitivity), 4-day discovery/reference blocks separated by one unused day. Missing labels are not clear; matched label availability may be outcome-dependent; within-bin timing and weather composition may differ. 2021 source geographic pairs <=1500km, >=4km, <=500m elevation, distinct blocks; no source climate matching available. Empirical standardized contrast error max per unordered block pair, source-only phase0, 90/95 quantile; block pairs share endpoints, no formal coverage guarantee. If calibration gate fails, no calibrated decisions. 2017 sample-only matching uses frozen V0.69 climate calipers and no reference outcomes or availability; evaluate afterward, retain reference failures. Full 412 plan but previously inspected data; no new independent year or causal biological evidence. Geographic distance and sampled coarse climate calipers do not ensure equal microclimate. No modeled probability layer release."
    (out/"summary.json").write_text(json.dumps(report,indent=2,allow_nan=False))
    compact={}
    for k,w in report["scenarios"].items():
        compact[k]={"calibration":w["calibration"],"source_sample_eligible":w["source_sample_eligible"],"target":{}}
        for phase,groups in w["target"].items():
            compact[k]["target"][phase]={name:{a:b for a,b in r.items() if a!="methods"}|{"methods":{m:{"capacity":z["capacity"],"disjoint_matching":z["disjoint_matching"]} for m,z in r["methods"].items()}} for name,r in groups.items()}
    print(json.dumps(dict(status=report["status"],source_geometry_pairs=report["source_geometry_pairs"],target_geometry_pairs=report["target_geometry_pairs"],scenarios=compact),allow_nan=False))
if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("source-plan","source","climate","annual","plan","out"):p.add_argument("--"+k,required=True)
    a=p.parse_args();run(a.source_plan,a.source,a.climate,a.annual,a.plan,a.out)
