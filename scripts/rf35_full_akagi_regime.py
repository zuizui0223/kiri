"""RF35: full survey-day ERA5, fixed physical regime gates, untouched v1.2.
All observed fog labels of target mountains excluded from training and selection.
ERA5 sampled every 3 hours; 9-hour consecutive contact proxy, not hourly duration.
"""
import glob,json,sys,shutil
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import expit
import rf28_physical_transfer as r
import rf30_protected_gate as p
import rf33_seasonal_physics as b
import rf34_seasonal_holdout as h
import realfog as core

O=Path("rf35"); O.mkdir(exist_ok=True)
K=h.K
REL=["rel_below","rel_within","rel_above","rel_near","rel_str_below","rel_str_within","rel_str_above","rel_offset","rel_no_near"]
GATED={
    "inversion":REL+["cell_"+k for k in REL]+["g_inv_contact","g_inv_delta","g_inv_cell_delta"],
    "persistence":["g_persist","g_persist_contact","g_persist_delta","g_persist_full","g_persist_base","g_persist_top","g_persist_night","g_persist_cold"],
    "transport":["g_transport","g_transport_contact","g_transport_qwind","g_transport_delta","g_transport_persist","g_transport_cold"],
}
GATE=sum(GATED.values(),[])
SEASON=b.GEO+b.SEAS
BASE=SEASON+["contact","contact_delta","base_gap","top_gap","full_cell_contact"]
RAW={k:b.BLOCKS[k]+b.INTER[k] for k in GATED}
RAW["inversion"]+=REL+["cell_"+k for k in REL]
ALL=list(dict.fromkeys(BASE+sum(RAW.values(),[])))
DEFS={"elevation90":b.GEO,"season_elevation90":SEASON,"instant_contact":BASE,
      "additive_physics":ALL,"gated_physics":BASE+GATE,
      **{"gated_without_"+k:BASE+[c for c in GATE if c not in v] for k,v in GATED.items()},
      **{"gated_only_"+k:BASE+v for k,v in GATED.items()}}
ALPHAS=[1.,4.,12.]
old_physics=b.physics

def relative(v,heights,weights):
    # Positive dT/dz between adjacent above-surface pressure levels.
    z=np.asarray(v["z"],float)/9.80665; t=np.asarray(v["t"],float)
    keep=(np.asarray(core.LV)<=float(v["sp"])/100)&np.isfinite(z+t)
    z,t=z[keep][::-1],t[keep][::-1]
    assert len(z)>=4 and np.all(np.diff(z)>0)
    gradient=np.diff(t)/np.diff(z)*1000
    ids=np.flatnonzero(gradient>0)
    ans=np.zeros(len(REL))
    if len(ids):
        # Contiguous inversion layers; pick nearest layer for each 90m bin.
        groups=np.split(ids,np.flatnonzero(np.diff(ids)>1)+1)
        low=np.array([z[g[0]] for g in groups]); high=np.array([z[g[-1]+1] for g in groups])
        strength=np.array([max(gradient[g]) for g in groups])
        for height,w in zip(heights,weights):
            gaps=np.maximum(np.maximum(low-height,height-high),0)
            j=np.argmin(gaps)
            if gaps[j]>1000:
                ans[8]+=w;continue
            k=0 if height<low[j] else 2 if height>high[j] else 1
            near=np.exp(-gaps[j]/500)
            ans[k]+=w*near; ans[3]+=w*near
            ans[4+k]+=w*near*strength[j]
            ans[7]+=w*near*np.clip((height-(low[j]+high[j])/2)/1000,-2,2)
    else: ans[8]=sum(weights)
    return dict(zip(REL,ans))

def gate(d,ts=None):
    # Gates specified before evaluation: continuous rather than hard classification.
    persist=np.clip(d["persistence_h"]/9,0,1)
    moisture=np.maximum(d["ivt700"],0)/(np.maximum(d["ivt700"],0)+100)
    transport=moisture*(.25+.75*d["contact"])
    cold=float((pd.Timestamp(ts)+pd.Timedelta(hours=9)).month in [11,12,1,2,3,4]) if ts is not None else 0.
    return dict(g_inv_contact=d["rel_near"]*d["contact"],
        g_inv_delta=d["rel_near"]*d["contact_delta"],g_inv_cell_delta=(d["cell_rel_near"]-d["rel_near"])*d["contact_delta"],g_persist=persist,
        g_persist_contact=persist*d["contact"],g_persist_delta=persist*d["contact_delta"],
        g_persist_full=persist*d["full_cell_persistence_h"]/9,
        g_persist_base=persist*d["base_gap"],g_persist_top=persist*d["top_gap"],
        g_persist_night=persist*d["night"],g_persist_cold=persist*cold,
        g_transport=transport,g_transport_contact=transport*d["contact"],
        g_transport_qwind=transport*d["qwind_native"],g_transport_delta=transport*d["contact_delta"],
        g_transport_persist=transport*persist,g_transport_cold=transport*cold)

def physics(v,prev,nh,nw,ch,cw,height,ts,lat,lon,full=None):
    d=old_physics(v,prev,nh,nw,ch,cw,height,ts,lat,lon,full)
    # Entire native-height support; point slope uses its RF33 observed-height support.
    d.update(relative(v,nh,nw))
    # Also retain relative inversion computed throughout full 500m cell for diagnostics.
    d.update({"cell_"+k:x for k,x in relative(v,*(full if full is not None else (nh,nw))).items()})
    d.update(gate(d,ts))
    assert np.isfinite(list(d.values())).all()
    return d

def schedule(A):
    rows=[]
    def emit(site,days,total):
        weight=total/(len(days)*8)
        for day in days:
            for hr in b.HOURS:
                utc=day+pd.Timedelta(hours=hr-9)
                rows.append(dict(site=site,t=utc.isoformat(),year=day.year,month=day.month,
                    quarter=(day.month-1)//3+1,hour=hr,weight=weight))
    for x in A.itertuples():
        days=pd.date_range(f"{x.year}-{x.start}",f"{x.year}-{x.end}")
        emit("Akagi",days,x.total_hours)
    emit("Tanzawa_Oyama",pd.date_range("2019-01-01","2019-12-31"),1.)
    S=pd.DataFrame(rows)
    assert len(S.query("site=='Akagi'"))==13704 and len(S)==16624
    assert not S.duplicated(["site","t"]).any()
    assert np.allclose(S[S.site=="Akagi"].groupby("year").weight.sum().to_numpy(),A.total_hours)
    return S

def prep():
    import rasterio as rio
    G,_,_,M=p.mapdata()
    with rio.open(r.one("v11/**/*_fog_by_month.tif")) as f:
        rr,cc=map(np.asarray,rio.transform.rowcol(f.transform,G.lo,G.la));A=f.read()[:,rr,cc]
    with rio.open(r.one("v12/**/*_fog_by_month.tif")) as f:
        B=f.read()[:,rr,cc]
    assert A.shape==B.shape==(12,len(G)) and np.array_equal(A[:,M==1],B[:,M==1])
    F=pd.read_csv("rf33prep/reference.csv");Q=pd.read_csv("rf33prep/points.csv")
    assert F[F.cam.isin(r.TEST)].eligible.all()
    for g in Q.itertuples():
        assert M[int(g.cell)]==1
        for cam in p.PROTECTED:
            x=F[F.cam==cam].iloc[0]
            assert p.km(g.lat,g.lon,x.lat,x.lon)>5
    for file in Path("rf33prep").iterdir():
        if file.is_file():shutil.copy(file,O/file.name)
    S=schedule(pd.read_csv(O/"akagi_observations.csv"));S.to_csv(O/"point_schedule.csv",index=False)
    print("RF35 full observation dates",S.groupby("site").size().to_dict(),"protected pixels",int((M!=1).sum()),flush=True)

def selftest():
    # Inversion 1000--1500m, equally weighted below/within/above.
    z=np.arange(14)[::-1]*500.;t=270.-z*.006
    t[z==1500]=t[z==1000]+2
    # Pressure ordering in core.LV corresponds to descending height.
    v=dict(z=z*9.80665,t=t,sp=101000)
    d=relative(v,np.array([900.,1200.,1600.]),np.repeat(1/3,3))
    assert all(d[k]>0 for k in ["rel_below","rel_within","rel_above"])
    assert np.isclose(d["rel_near"],sum(d[k] for k in ["rel_below","rel_within","rel_above"]))
    v["t"]=270.-z*.006
    d=relative(v,np.array([1200.]),np.array([1.]))
    assert d["rel_no_near"]==1 and d["rel_near"]==0
    print("RF35 relative inversion selftest passed",flush=True)

def read_shards(mode,n):
    files=sorted(glob.glob(f"allwx/**/{mode}-*.csv.gz",recursive=True))
    assert len(files)==n,(mode,len(files),n)
    return pd.concat([pd.read_csv(x) for x in files],ignore_index=True)

def score():
    Y=pd.read_csv("rf34input/camera_phase_features.csv")
    C=pd.read_csv("prep/camera_schedule.csv");S=pd.read_csv("prep/point_schedule.csv")
    Q=pd.read_csv("prep/points.csv");F=pd.read_csv("prep/reference.csv")
    A=pd.read_csv("prep/akagi_observations.csv")
    V=pd.read_csv("rf28prep/frames.csv");V["month"]=pd.to_datetime(V.t0).dt.month
    W=read_shards("camera",24)
    assert not W.duplicated(K+["t"]).any()
    W=W.merge(C[["t","month","hour"]],on="t",validate="m:1")
    assert (W.hr==W.hour).all() and (W.groupby(K+["month"]).size()==20).all()
    features=list(dict.fromkeys(b.FEATS+GATE))
    WX=W.groupby(K+["month"],as_index=False)[features].mean()
    counts=V.groupby(K+["month"],as_index=False).agg(weight=("seen","size"))
    Z=counts.merge(WX,on=K+["month"],validate="1:1")
    Z["phase"]=(Z.month-5)//2+1
    Ynew=h.mean(Z,K+["phase"],features)
    # RF34 uses the same fixed camera phase baseline and observation support.
    Y=Y.merge(Ynew[K+["phase"]+features],on=K+["phase"],validate="1:1",suffixes=("","_replay"))
    assert len(Y)==1386
    for c in b.FEATS:
        assert np.max(abs(Y[c]-Y[c+"_replay"]))<1e-3*max(1.,Y[c].abs().max()),c
        Y[c]=Y.pop(c+"_replay")
    D=S.merge(read_shards("point",160),on=["site","t"],validate="1:1",how="outer",indicator=True)
    assert len(D)==16624 and (D._merge=="both").all()
    assert np.isfinite(D[features+["period_coarse","native_direct"]]).all().all()
    D.drop(columns="_merge").to_csv(O/"point_timeseries.csv.gz",index=False)
    H=Y[Y.cam.isin(r.TEST)].copy();assert H.eligible.all()
    target=pd.concat([H,Q.assign(region=Q.site)],ignore_index=True)
    tr=r.exclusion(Y[~Y.cam.isin(r.TEST)],target)
    assert tr.region.nunique()==7 and not set(tr.region)&set(target.region)
    # Fixed held-out regions, including Oyama: never used for hyperparameters.
    lomo=[]
    for region,v in tr.groupby("region"):
        q=r.exclusion(tr,v);assert q.region.nunique()>=4
        for m,cols in DEFS.items():
            for alpha in ALPHAS:
                pred=h.pred(q,v,cols,alpha)
                err=v.assign(err=100*abs(pred-v.seen)).groupby("cam").err.mean().mean()
                lomo.append(dict(region=region,arm=m,alpha=alpha,mae_pp=err))
    L=pd.DataFrame(lomo);L.to_csv(O/"training_lomo.csv",index=False)
    LM=L.groupby(["arm","alpha"],as_index=False).mae_pp.mean()
    LM.to_csv(O/"training_lomo_macro.csv",index=False)
    chosen=LM.loc[LM.groupby("arm").mae_pp.idxmin()].set_index("arm").alpha.to_dict()
    # Dynamic year-month-hour weather, not year-invariant climatological correction.
    pts=h.mean(D,["site","year","month","quarter","hour"],features+["period_coarse","native_direct"]).merge(Q,on="site",validate="m:1")
    pts["baseline"]=pts.period_coarse;pts["raw_baseline"]=pts.period_coarse
    H["protocol"]="camera_only"; models=["baseline",*DEFS,*[m+"_alpha4" for m in DEFS]]
    for m,cols in DEFS.items():
        for suffix,alpha in [("",chosen[m]),("_alpha4",4.)]:
            H[m+suffix]=h.pred(tr,H,cols,alpha)
            pts[m+suffix]=h.pred(tr,pts,cols,alpha)
    H.to_csv(O/"camera_predictions.csv.gz",index=False)
    pts.to_csv(O/"point_predictions.csv.gz",index=False)
    CS=h.camera_scores(H,models);CS.to_csv(O/"camera_phase_scores.csv",index=False)
    labels=pd.read_csv("rf34input/akagi_month_observed.csv");hrs=pd.read_csv("rf34input/akagi_hour_observed.csv")
    assert abs(hrs.observed_hours.sum()-A.fog_hours.mean())<2
    ak=pts[pts.site=="Akagi"];oy=pts[pts.site=="Tanzawa_Oyama"]
    sc,mo,hr=h.akagi_score(ak,labels,hrs,"camera_only",models+["native_direct"])
    sc.to_csv(O/"akagi_scores.csv",index=False);mo.to_csv(O/"akagi_month_predictions.csv.gz",index=False);hr.to_csv(O/"akagi_hour_predictions.csv",index=False)
    # Independent all-day Oyama quarter/hour observation in the same year.
    oy=h.mean(oy,["quarter","hour"],models+["native_direct"]).merge(pd.read_csv("prep/oyama_labels.csv"),on=["quarter","hour"],validate="1:1")
    assert len(oy)==32
    yoy=[]
    for m in models+["native_direct"]:
        for season,x in [("all",oy),*[(str(k),v) for k,v in oy.groupby("quarter")]]:
            yoy.append(dict(arm=m,quarter=season,n=len(x),mae_pp=100*abs(x[m]-x.observed).mean(),bias_pp=100*(x[m]-x.observed).mean()))
    pd.DataFrame(yoy).to_csv(O/"oyama_scores.csv",index=False);oy.to_csv(O/"oyama_predictions.csv",index=False)
    # Document that each full calendar date is represented; unknown downtime uniformly allocated.
    D.groupby(["site","year","month"],as_index=False).agg(samples=("t","size"),exposure=("weight","sum")).to_csv(O/"coverage.csv",index=False)
    # Paired deltas, negative = improved; per-site/season not selected on test.
    rows=[]
    for (site,phase),q in CS.groupby(["site","phase"]):
        base=q.set_index("arm").mae_pp
        rows += [dict(site=site,panel=phase,arm=m,mae_pp=base[m],delta_vs_elevation90_pp=base[m]-base["elevation90"]) for m in models]
    for panel,q in sc[sc.unit=="pp"].groupby("panel"):
        base=q.set_index("arm").mae
        rows += [dict(site="Akagi",panel=panel,arm=m,mae_pp=base[m],delta_vs_elevation90_pp=base[m]-base["elevation90"]) for m in models]
    for quarter,q in pd.DataFrame(yoy).groupby("quarter"):
        base=q.set_index("arm").mae_pp
        rows += [dict(site="Tanzawa_Oyama",panel=quarter,arm=m,mae_pp=base[m],delta_vs_elevation90_pp=base[m]-base["elevation90"]) for m in models]
    pd.DataFrame(rows).to_csv(O/"paired_deltas.csv",index=False)
    report=pd.DataFrame(rows);print(report[report.arm.isin(["baseline","elevation90","season_elevation90","additive_physics","gated_physics","gated_without_inversion","gated_without_transport","gated_without_persistence"]) & report.panel.isin(["all","monthly_year_55","annual_8","pooled"])].pivot(index=["site","panel"],columns="arm",values="mae_pp").round(2).to_string(),flush=True)
    (O/"decision.json").write_text(json.dumps(dict(release_modified=False,protected_pixels=1789,akagi_days=1713,akagi_slots=13704,oyama_slots=2920,train_regions=sorted(tr.region.unique()),heldout_sites=sorted(list(H.site.unique())+list(Q.site)),chosen_alpha=chosen,gate_scales={"inversion_decay_m":500,"inversion_max_gap_m":1000,"transport_half_saturation_kg_m_s":100,"contact_history_h":9},limitations="Previously inspected mountain summaries; new full-period weather, not newly collected observations. Three-hour sampling; exact downtime unknown; camera predictors use climatological snapshots and phase baselines; no national raster written."),indent=2))

if __name__=="__main__":
    command=sys.argv[1]
    if command in ["point","camera"]:
        b.physics=physics
        b.weather(command,int(sys.argv[2]),int(sys.argv[3]))
    else:globals()[command]()
