"""V0.54 label-only external temporal feasibility census, 2019.

Use the archived V0.45 metadata plan, not its fog outcomes, and 24 fixed
48-hour periods not intersecting the original 192 sampled slots. No ERA5
download or model fitting; retain all planned sites and observation failures.
"""
import argparse,concurrent.futures,json,pathlib
import numpy as np
import pandas as pd
from scripts import global_visibility as gv
from scripts.fresh_global_calendar import blocks,outside
from scripts.satellite_subgrid_audit import solar_regime
from scripts.external_profile_benchmark import counts,enough
from kiri.external_temporal_calendar import calendar,label_windows,positive_run_count,YEAR
KEYS=["STATION","slot"]

def get_plan(root,trainplan=None):
    p=json.loads((pathlib.Path(root)/"plan.json").read_text())
    s=pd.DataFrame(p["sites"])
    if p["year"]!=YEAR or len(s)!=520 or s.id.duplicated().any() or s.block.duplicated().any():raise ValueError("wrong archived global plan")
    if not outside(s.LON,s.LAT).all() or not s.source_key.str.startswith("2019/").all():raise ValueError("wrong geography/year")
    c=calendar()
    if set(c.slot)&set(pd.to_datetime(p["schedule"],utc=True)):raise ValueError("old validation date overlap")
    if trainplan is not None:
        t=pd.read_csv(pathlib.Path(trainplan)/"station_plan.csv",dtype={"id":str})
        if len(t)!=240 or set(s.id)&set(t.id) or set(s.block)&set(blocks(t.LON,t.LAT)):raise ValueError("2021 training station/block overlap")
    return p,s,c

def acquire(root,trainplan,out,shard,nshards):
    out=pathlib.Path(out);out.mkdir(parents=True,exist_ok=True)
    p,s,c=get_plan(root,trainplan)
    if not 0<=shard<nshards:raise ValueError("shard")
    s=s.sort_values("id").iloc[shard::nshards]
    gv.YEAR=YEAR
    def one(r):
        d,m=gv.process((r["source_key"],r["zone"]))
        # Same metadata, report decoder and coordinate constraints as V0.45.
        d=d[d.STATION.eq(r["id"])&d.slot.isin(c.slot)&outside(d.LONGITUDE,d.LATITUDE)&
              d.ELEVATION.between(-100,5000)&(d.LATITUDE-r["LAT"]).abs().le(.03)&
              ((d.LONGITUDE-r["LON"]+180)%360-180).abs().le(.03)].copy()
        d=d[np.asarray(blocks(d.LONGITUDE,d.LATITUDE),dtype=str)==r["block"]].copy()
        d["block"]=r["block"];d["zone"]=r["zone"]
        d["metadata_elevation_m"]=float(r["ELEV(M)"])
        # Preserve all matched reports, including unknown labels. No positive
        # enrichment, replacement, or filter on weather code availability.
        m.update(station=r["id"],contiguous_calendar_rows=len(d));return d,m
    frames=[];ledger=[]
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
        fs={ex.submit(one,r):r for r in s.to_dict("records")}
        for f in concurrent.futures.as_completed(fs):
            try:d,m=f.result();frames.append(d)
            except Exception as e:m=dict(status="failed",station=fs[f]["id"],error=repr(e))
            ledger.append(m)
    pd.DataFrame(ledger).to_csv(out/"ledger.csv",index=False)
    if not frames:raise RuntimeError("no station retrieval")
    d=pd.concat(frames,ignore_index=True)
    if d.duplicated(KEYS).any():raise ValueError("duplicate archive keys")
    d.to_csv(out/"hourly_windows.csv.gz",index=False)
    report=dict(status="external_temporal_observations",shard=shard,planned=len(s),
        downloaded=sum(x["status"]=="ok" for x in ledger),rows=len(d),known=int(d.fog.notna().sum()),fog=int(d.fog.eq(1).sum()))
    print(json.dumps(report))
    if report["downloaded"]<.8*len(s):raise RuntimeError("insufficient archive downloads")

def audit(root,trainplan,shards,out,nshards):
    out=pathlib.Path(out);out.mkdir(parents=True,exist_ok=True)
    p,s,c=get_plan(root,trainplan)
    paths=sorted(pathlib.Path(shards).rglob("hourly_windows.csv.gz"))
    if len(paths)!=nshards:raise ValueError("missing shard")
    d=pd.concat([pd.read_csv(f,dtype={"STATION":str},low_memory=False) for f in paths],ignore_index=True)
    for k in ("slot","time"):d[k]=pd.to_datetime(d[k],utc=True,errors="raise")
    if d.duplicated(KEYS).any() or not d.slot.isin(c.slot).all() or set(d.STATION)-set(s.id) or not d.fog.dropna().isin([0,1]).all():raise ValueError("wrong archive identity")
    sites=s.rename(columns={"id":"STATION","LON":"LONGITUDE","LAT":"LATITUDE","ELEV(M)":"ELEVATION"})
    frame=sites[["STATION","LONGITUDE","LATITUDE","ELEVATION","block","zone"]].merge(c,how="cross")
    obs=d[KEYS+["fog","time","ELEVATION","LONGITUDE","LATITUDE","weather_code_available"]].rename(columns={x:x+"_obs" for x in ("ELEVATION","LONGITUDE","LATITUDE")})
    q=frame.merge(obs,on=KEYS,how="left",validate="one_to_one").sort_values(KEYS)
    # Retain archive label support separately from model-matching geometry.
    q["archive_fog"]=q.fog
    geo=(q.ELEVATION-q.ELEVATION_obs).abs().le(100)&(q.LATITUDE-q.LATITUDE_obs).abs().le(.03)&((q.LONGITUDE-q.LONGITUDE_obs+180)%360-180).abs().le(.03)
    # Require the same nominal nearest .25-degree column for target label.
    cell=lambda x:np.floor(x*4+.5)/4
    geo &= cell(q.LATITUDE).eq(cell(q.LATITUDE_obs))&((cell(q.LONGITUDE)+360)%360).eq((cell(q.LONGITUDE_obs)+360)%360)
    q["fog"]=q.fog.where(geo)
    q["day"]=q.slot.dt.strftime("%Y-%m-%d")
    q["illumination"]=solar_regime(q)
    q["elevation_band"]=np.where(q.ELEVATION.ge(1500),"high1500",np.where(q.ELEVATION.ge(500),"mid500","low500"))
    first=pd.Timestamp("2019-01-01",tz="UTC")
    results=[]
    for (_,window),g in q.groupby(["STATION","window"],sort=False):
        if len(g)!=48 or not np.array_equal(g.hour_in_window.to_numpy(),np.arange(48)):raise ValueError("incomplete window")
        z=g[KEYS+["window","hour_in_window","block","zone","ELEVATION","elevation_band","day","illumination","archive_fog","fog"]].copy()
        t=(g.time-first).dt.total_seconds().to_numpy()/60
        for k in (2,3,6,12):
            z["run"+str(k)]=label_windows(g.fog,t,g.hour_in_window,k)
        z["lag1"]=g.fog.shift(1)
        dt=np.r_[np.nan,np.diff(t)]
        z["lag1"]=z.lag1.where((dt>=30)&(dt<=90))
        results.append(z)
    v=pd.concat(results,ignore_index=True)
    if len(v)!=len(frame):raise ValueError("denominator mismatch")
    report=dict(status="external_2019_temporal_label_support_not_model_skill",year=YEAR,
        source_plan_run=49042745373,planned_stations=len(s),planned_hours=len(c),planned_rows=len(frame),
        observed_reports=len(d),archive_known_labels=int(v.archive_fog.notna().sum()),
        geometry_matched_labels=int(v.fog.notna().sum()),groups={})
    for name,g in [("all",v),("low500",v[v.elevation_band.eq("low500")]),("mid500",v[v.elevation_band.eq("mid500")]),("high1500",v[v.elevation_band.eq("high1500")])]:
        r=dict(planned=len(g),planned_stations=int(g.STATION.nunique()),
            known=counts(g[g.fog.isin([0,1])]),unknown=int(g.fog.isna().sum()),windows={},transitions={})
        for state in (0,1):
            a=g[g.fog.isin([0,1])&g.lag1.eq(state)&g.hour_in_window.ge(3)]
            r["transitions"][str(state)]=dict(counts=counts(a),gate=enough(a,30))
        for k in (2,3,6,12):
            # Align with V0.53: first three hours reserved for antecedents.
            a=g[g.hour_in_window.between(3,48-k)].copy()
            z=a[a["run"+str(k)].isin([0,1])].copy()
            z["fog"]=z["run"+str(k)]
            pos=z[z.fog.eq(1)]
            r["windows"][str(k)]=dict(planned_starts=len(a),known=counts(z),gate=enough(z,30),
                distinct_positive_station_windows=int(pos[["STATION","window"]].drop_duplicates().shape[0]),
                known_fraction=len(z)/len(a) if len(a) else None)
        report["groups"][name]=r
    v.to_csv(out/"window_label_support.csv.gz",index=False)
    d.to_csv(out/"hourly_windows.csv.gz",index=False)
    (out/"plan.json").write_text(json.dumps(dict(year=YEAR,sites=p["sites"],schedule=c.assign(slot=c.slot.astype(str)).to_dict("records")),indent=2))
    report["warning"]="Label-only feasibility, not model skill. Uses V0.45 preexisting station metadata and newly selected contiguous dates disjoint from its sparse 192 times. 2021 model station IDs and blocks excluded. 2019 year previously used in other project analyses, not untouched for all hypotheses. Unknown observations or geometry mismatch are not clear skies. Run labels require all known consecutive nominal-hour reports with valid actual time spacing; overlapping windows are not independent events or continuous fog. Fixed sample not area-representative or annual exposure. No model fit or ERA5 acquisition in this run."
    (out/"summary.json").write_text(json.dumps(report,indent=2,allow_nan=False));print(json.dumps(report,allow_nan=False))
if __name__=="__main__":
    p=argparse.ArgumentParser();sub=p.add_subparsers(dest="mode",required=True)
    a=sub.add_parser("acquire");b=sub.add_parser("audit")
    for parser in (a,b):
        for k in ("root","trainplan","out"):parser.add_argument("--"+k,required=True)
        parser.add_argument("--nshards",type=int,default=4)
    a.add_argument("--shard",type=int,required=True)
    b.add_argument("--shards",required=True)
    z=p.parse_args()
    if z.mode=="acquire":acquire(z.root,z.trainplan,z.out,z.shard,z.nshards)
    else:audit(z.root,z.trainplan,z.shards,z.out,z.nshards)
