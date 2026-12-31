"""RF34: new seasonal and hourly observations on existing held-out mountains.
Reuses RF33 weather; no national raster writing or fitting target labels.
"""
import glob,sys,json
from pathlib import Path
import numpy as np,pandas as pd
from scipy.special import expit
from scipy.optimize import brentq
import rf28_physical_transfer as r
import rf30_protected_gate as p
import rf33_seasonal_physics as b
from rf34a_akagi_digitize import digitize

O=Path("rf34");O.mkdir(exist_ok=True)
K=["cam","h","hr"]
GEO=b.GEO
GROUP={**{k:list(v)+b.INTER[k] for k,v in b.BLOCKS.items()}}
# Regime interactions: inversion near a mountain in-cloud vs above the cloud
# layer; persistence conditional on native-to-coarse contact difference.
RINT={"inversion":["inv_contact","inv_above"],"persistence":["persist_overlap_delta"],"transport":["qwind_contact"]}
EXT=sum(RINT.values(),[])
FEATURES=b.FEATS+EXT
def enrich(D):
    D=D.copy()
    D["inv_contact"]=D.inv_strength*D.contact
    D["inv_above"]=D.inv_strength*D.top_gap
    D["persist_overlap_delta"]=D.persistence_h*D.contact_delta
    D["qwind_contact"]=D.qwind_native*D.contact
    return D

def arms():
    geo=GEO;season=geo+b.SEAS
    phys=geo+b.PHYS
    base=season+sum(GROUP.values(),[])
    reg=base+EXT
    return {"elevation":geo,"season_elevation":season,"physics":phys,
            "season_physics":base,"regime_physics":reg,
            **{"add_"+k:season+GROUP[k] for k in GROUP},
            **{"without_"+k:[c for c in reg if c not in GROUP[k]+RINT.get(k,[])] for k in GROUP}}
def mean(D,key,cols,w="weight"):
    rows=[]
    for k,x in D.groupby(key,sort=True):
        k=k if isinstance(k,tuple) else (k,)
        rows.append(dict(zip(key,k),weight=x[w].sum(),**{c:float(np.average(x[c],weights=x[w])) for c in cols}))
    return pd.DataFrame(rows)
def stat(D,cols):
    return {k:float(np.average(D[k],weights=D.weight)) for k in cols}

def camera_panel():
    import rasterio as rio,cloudline as cl
    G,A,B,M=p.mapdata()
    # Exact release monthly maps, with equality of all method-1 cells.
    with rio.open(r.one("v11/**/*_fog_by_month.tif")) as f:
        rr,cc=map(np.asarray,rio.transform.rowcol(f.transform,G.lo,G.la));raw=f.read()[:,rr,cc]*1e-4
    with rio.open(r.one("v12/**/*_fog_by_month.tif")) as f:
        pub=f.read()[:,rr,cc]*1e-4
    assert raw.shape==pub.shape==(12,len(G)) and np.array_equal(raw[:,M==1],pub[:,M==1])
    F=pd.read_csv("rf33input/camera_features.csv")
    N=pd.read_csv("rf31geom/native_dem_samples.csv.gz")
    V=pd.read_csv("rf28prep/frames.csv")
    V["month"]=pd.to_datetime(V.t0).dt.month
    assert V.month.between(5,10).all()
    VV=V.groupby(K+["month"],as_index=False).agg(seen=("seen","mean"),n=("seen","size"))
    assert not VV.duplicated(K+["month"]).any()
    check=mean(VV.rename(columns={"n":"weight"}),K,["seen"])
    C=F.merge(check,on=K,validate="1:1",suffixes=("","_replay"))
    assert len(C)==len(F) and np.max(abs(C.seen-C.seen_replay))<1e-8
    # Reconstruct released and raw all-hour monthly means on exact same 90m
    # support as RF31. Daily cycle and monthly layer are separate products;
    # reconstruct their joint distribution using anchored additive log odds.
    rec=[]
    for cam,g in F.groupby("cam"):
        f=g.iloc[0]
        ids=np.flatnonzero(np.hypot((G.la-f.lat)*111200,(G.lo-f.lon)*111320*np.cos(np.radians(f.lat)))<=cl.VIEW[cam][2])
        nn=N[N.cell.isin(ids)]
        for h,x in g.groupby("h"):
            S=nn[abs(nn.height-h)<=100].copy();assert len(S)>=3
            w=np.exp(-.5*((S.height.to_numpy()-h)/50)**2);w/=w.sum()
            ix=S.cell.to_numpy()
            for row in x.itertuples():
                assert abs(float(w@A[row.hr//3-3,ix])-row.raw_baseline)<2e-6
                assert abs(float(w@B[row.hr//3-3,ix])-row.baseline)<2e-6
                q=VV[(VV.cam==cam)&(VV.h==h)&(VV.hr==row.hr)].sort_values("month")
                mo=q.month.to_numpy();n=q.n.to_numpy()
                def anchor(z,target):
                    # Add one intercept so observation-exposure weighted warm mean
                    # equals the released warm hour value exactly.
                    l=r.log(z[mo-1]);c=brentq(lambda c:np.average(expit(l+c),weights=n)-np.clip(target,.005,.995),-30,30)
                    return expit(l+c)
                rp=anchor(raw[:,ix]@w,row.raw_baseline)
                bp=anchor(pub[:,ix]@w,row.baseline)
                if row.eligible:assert np.allclose(rp,bp,atol=1e-10)
                for m,rv,bv in zip(mo,rp,bp):rec.append(dict(cam=cam,h=h,hr=row.hr,month=m,raw_baseline=rv,baseline=bv))
    B0=pd.DataFrame(rec)
    files=sorted(glob.glob("camwx/**/camera-*.csv.gz",recursive=True));assert len(files)==24
    W=pd.concat([pd.read_csv(x) for x in files],ignore_index=True)
    C=pd.read_csv("rf33prep/camera_schedule.csv")
    W=W.merge(C[["t","month","hour"]],on="t",validate="m:1")
    assert (W.hr==W.hour).all()
    W=enrich(W)
    count=W.groupby(K+["month"]).size();assert (count==20).all()
    wx=W.groupby(K+["month"],as_index=False)[FEATURES].mean()
    # Keep observations that use complete, shared band/hour support across
    # all three warm-season phases and >=15 images in every phase.
    Z=VV.merge(B0,on=K+["month"],validate="1:1").merge(wx,on=K+["month"],validate="1:1")
    Z["phase"]=(Z.month-5)//2+1;Z["weight"]=Z.n
    Y=mean(Z,K+["phase"],["seen","baseline","raw_baseline"]+FEATURES)
    n=Y.groupby(K).weight.agg(["size","min"]).reset_index()
    good=n[(n["size"]==3)&(n["min"]>=15)][K]
    Y=Y.merge(good,on=K,validate="m:1")
    static=F[K+["site","region","lat","lon","eligible"]+GEO]
    Y=Y.merge(static,on=K,validate="m:1")
    assert set(r.TEST)<=set(Y.cam) and Y[Y.cam.isin(r.TEST)].eligible.all()
    Y.to_csv(O/"camera_phase_features.csv",index=False)
    return Y

def point_panel():
    D=enrich(pd.read_csv("rf33input/point_timeseries.csv.gz"))
    assert len(D)==3960 and len(D[D.site=="Tanzawa_Oyama"])==2920
    Q=pd.read_csv("rf33prep/points.csv")
    # RF33 actual survey exposure and no target observations merged into train.
    ak=D[D.site=="Akagi"].copy();oy=D[D.site=="Tanzawa_Oyama"].copy()
    pa=mean(ak,["site","month","hour"],FEATURES+["period_coarse"]).merge(Q,on="site",validate="m:1")
    po=mean(oy,["site","quarter","hour"],FEATURES+["period_coarse"]).merge(Q,on="site",validate="m:1")
    lab=pd.read_csv("rf33prep/oyama_labels.csv")
    po=po.merge(lab.rename(columns={"observed":"seen"}),on=["quarter","hour"],validate="1:1")
    for d,cam in [(pa,900002),(po,900001)]:
        d["region"]=d.site;d["cam"]=cam;d["baseline"]=d.period_coarse;d["raw_baseline"]=d.period_coarse
    return D,pa,po

def pred(tr,te,cols,alpha):
    return expit(r.log(te.baseline.to_numpy())+b.fit(tr,te,cols,alpha=alpha))
def cv(tr,defs):
    rows=[]
    for region,v in tr.groupby("region"):
        q=r.exclusion(tr,v)
        assert q.region.nunique()>=4
        for model,cols in defs.items():
            for alpha in [1.,4.,12.]:
                a=pred(q,v,cols,alpha)
                z=v.assign(pred=a);z["err"]=abs(z.pred-z.seen)*100
                err=z.groupby("cam").err.mean().mean()
                rows.append(dict(region=region,arm=model,alpha=alpha,mae_pp=err))
    L=pd.DataFrame(rows);L.to_csv(O/"training_lomo.csv",index=False)
    S=L.groupby(["arm","alpha"],as_index=False).mae_pp.mean()
    S.to_csv(O/"training_lomo_macro.csv",index=False)
    choose=S.loc[S.groupby("arm").mae_pp.idxmin()].set_index("arm").alpha.to_dict()
    candidates=["elevation","season_elevation","physics","season_physics","regime_physics","add_persistence","add_inversion","add_transport"]
    win=S[S.arm.isin(candidates)].sort_values(["mae_pp","arm","alpha"]).iloc[0]
    return choose,str(win.arm),float(win.alpha)

def camera_scores(Q,models):
    rows=[]
    for (prot,site),g in Q.groupby(["protocol","site"]):
        for m in models:
            # Phase-wise and overall by cell; within-band/hour seasonal amplitude.
            y=g.copy()
            y["err"]=abs(y[m]-y.seen)*100
            for ph,p0 in [("all",y),*[(str(k),v) for k,v in y.groupby("phase")]]:
                rows.append(dict(protocol=prot,site=site,phase=ph,arm=m,n=len(p0),mae_pp=p0.err.mean(),bias_pp=100*(p0[m]-p0.seen).mean()))
            yc=y.seen-y.groupby(K).seen.transform("mean");pc=y[m]-y.groupby(K)[m].transform("mean")
            rows.append(dict(protocol=prot,site=site,phase="within_band_hour",arm=m,n=len(y),mae_pp=100*abs(yc-pc).mean(),bias_pp=100*(pc-yc).mean()))
    return pd.DataFrame(rows)

def annual_table():
    return pd.read_csv("rf33prep/akagi_observations.csv")

def akagi_score(ag,labels,hour_labels,protocol,model_cols):
    annual=annual_table();monthly=[];hour=[];summary=[]
    M=mean(ag,["year","month"],model_cols).merge(labels,on=["year","month"],validate="1:1")
    assert len(M)==len(labels)==55
    A=mean(ag,["year"],model_cols).merge(annual[["year","fog_hours","total_hours"]],on="year",validate="1:1")
    A["observed"]=A.fog_hours/A.total_hours
    H=ag.groupby("hour").weight.sum()
    # Model bins represent 3 hours around nominal timestamps. Compare total
    # annual-mean fog hours per hour in centered non-overlapping 3h bins.
    h=hour_labels.copy();h["bin"]=((h.hour+1)//3*3)%24
    measured=h.groupby("bin").observed_hours.mean()
    HH=mean(ag,["hour"],model_cols)
    HH["observed_hours"]=HH.hour.map(measured)
    for m in model_cols:
        M0=M[["year","month","observed",m]].rename(columns={m:"predicted"}).assign(protocol=protocol,arm=m);monthly.append(M0)
        Y=A[["year","observed",m]]
        obs=A.fog_hours.sum()/A.total_hours.sum();predicted=np.average(A[m],weights=A.total_hours)
        e=100*abs(M[m]-M.observed)
        summary.append(dict(protocol=protocol,arm=m,panel="monthly_year_55",mae=e.mean(),unit="pp"))
        y=M.groupby("month")[["observed",m]].mean()
        summary.append(dict(protocol=protocol,arm=m,panel="monthly_climatology_7",mae=100*abs(y[m]-y.observed).mean(),unit="pp"))
        for mon,x in M.groupby("month"):
            summary.append(dict(protocol=protocol,arm=m,panel=f"month_{mon}",mae=100*abs(x[m]-x.observed).mean(),unit="pp"))
        summary.append(dict(protocol=protocol,arm=m,panel="annual_8",mae=100*abs(Y[m]-Y.observed).mean(),unit="pp"))
        summary.append(dict(protocol=protocol,arm=m,panel="pooled",mae=100*abs(predicted-obs),unit="pp"))
        q=HH[m]*HH.hour.map(H)/24 # 3-hour bin exposure divided by 3 and 8 years
        obs=HH.observed_hours.to_numpy()
        shape=q/q.mean();oshape=obs/obs.mean()
        hour.append(pd.DataFrame(dict(protocol=protocol,arm=m,hour=HH.hour,observed_hours=obs,predicted_hours=q,observed_relative=oshape,predicted_relative=shape)))
        summary.append(dict(protocol=protocol,arm=m,panel="hour_absolute_8",mae=abs(q-obs).mean(),unit="hours/year"))
        summary.append(dict(protocol=protocol,arm=m,panel="hour_shape_8",mae=100*abs(shape-oshape).mean(),unit="% of mean"))
        ni=HH.hour.isin([0,3,21]);di=HH.hour.isin([9,12,15])
        summary.append(dict(protocol=protocol,arm=m,panel="night_day_ratio_error",mae=abs(q[ni].mean()/q[di].mean()-obs[ni].mean()/obs[di].mean()),unit="ratio"))
    return pd.DataFrame(summary),pd.concat(monthly,ignore_index=True),pd.concat(hour,ignore_index=True)

def main():
    labels,hours=digitize("fig34/drawings.json")
    # Exact chart extraction checked before model fitting; original table's sum.
    A=annual_table();assert abs(hours.observed_hours.sum()-A.fog_hours.mean())<2
    labels.to_csv(O/"akagi_month_observed.csv",index=False);hours.to_csv(O/"akagi_hour_observed.csv",index=False)
    Y=camera_panel();D,pa,po=point_panel();defs=arms()
    H=Y[Y.cam.isin(r.TEST)].copy()
    tr=r.exclusion(Y[~Y.cam.isin(r.TEST)],pd.concat([H,pa,po],ignore_index=True))
    assert tr.region.nunique()==7 and not set(tr.region)&set(H.region)
    chosen,best,bestalpha=cv(tr,defs)
    cams=[];aks=[];months=[];hourly=[]
    print("TRAIN ONLY LOMO winner",best,bestalpha,chosen,flush=True)
    # Point-year-month-hour actual survey rows. Correction evaluated at pooled
    # month-hour support, then applied to each year's period core.
    X=mean(D[D.site=="Akagi"],["year","month","hour"],["period_coarse"])
    X["baseline"]=X.period_coarse
    # Re-evaluate exactly RF33 fixed quarter-hour shifts with new independent chart labels.
    P=pd.read_csv("rf33input/group_predictions.csv.gz")
    for prot,z in P[P.panel=="akagi"].groupby("protocol"):
        v=z.copy();v["shift_frozen_subgrid"]=r.log(v.frozen_subgrid)-r.log(v.baseline)
        use=["frozen_subgrid","elevation_refit","elevation_refit_alpha4","physics","physics_alpha4","season_elevation","season_elevation_alpha4","season_physics","season_physics_alpha4",*[f"without_{k}{s}" for k in GROUP for s in ["","_alpha4"]]]
        q=X.copy();q["quarter"]=(q.month-1)//3+1
        q=q.merge(v[["quarter","hour",*["shift_"+m for m in use]]],on=["quarter","hour"],validate="m:1")
        for m in use:q[m]=expit(r.log(q.baseline.to_numpy())+q["shift_"+m])
        sc,mo,hr=akagi_score(q,labels,hours,"RF33_"+prot,["baseline",*use]);aks.append(sc);months.append(mo);hourly.append(hr)
    for prot,train in [("camera_season_only",tr),("oyama_development",pd.concat([tr,po],ignore_index=True))]:
        cam=H.copy();cam["protocol"]=prot
        point=pa.copy()
        # Same inner-CV alpha chosen from training cameras only. Fixed-alpha4
        # comparison also covers nocturnal extension in Oyama development.
        for name,cols in defs.items():
            for tag,alpha in [("",chosen[name]),("_alpha4",4.)]:
                arm=name+tag;cam[arm]=pred(train,cam,cols,alpha)
                point["shift_"+arm]=b.fit(train,point,cols,alpha=alpha)
        cam["selected"]=pred(train,cam,defs[best],bestalpha)
        point["shift_selected"]=b.fit(train,point,defs[best],alpha=bestalpha)
        models=["baseline","selected"]+[m+s for m in defs for s in ["","_alpha4"]]
        cams.append(cam)
        q=X.merge(point[["month","hour",*["shift_"+m for m in models[1:]]]],on=["month","hour"],validate="m:1")
        for m in models[1:]:q[m]=expit(r.log(q.baseline.to_numpy())+q["shift_"+m])
        sc,mo,hr=akagi_score(q,labels,hours,prot,models);aks.append(sc);months.append(mo);hourly.append(hr)
    CP=pd.concat(cams,ignore_index=True);CP.to_csv(O/"camera_predictions.csv.gz",index=False)
    C=camera_scores(CP,models);C.to_csv(O/"camera_phase_scores.csv",index=False)
    A=pd.concat(aks,ignore_index=True);A.to_csv(O/"akagi_time_scores.csv",index=False)
    pd.concat(months,ignore_index=True).to_csv(O/"akagi_month_predictions.csv.gz",index=False)
    pd.concat(hourly,ignore_index=True).to_csv(O/"akagi_hour_predictions.csv",index=False)
    print("CAMERA",C.query("phase=='all'").pivot(index=["protocol","site"],columns="arm",values="mae_pp")[["baseline","elevation","season_elevation","physics","season_physics","regime_physics","selected"]].round(2).to_string(),flush=True)
    print("AKAGI",A[A.arm.isin(["baseline","selected","elevation","season_physics","regime_physics","elevation_refit","physics_alpha4","season_physics_alpha4"])].pivot(index=["protocol","panel"],columns="arm",values="mae").round(2).to_string(),flush=True)
    (O/"decision.json").write_text(json.dumps(dict(release_modified=False,train_regions=sorted(tr.region.unique()),test_sites=sorted(H.site.unique()),new_labels={"akagi_month_year":55,"akagi_hour_bars":24,"camera_two_month_rows":len(Y[Y.cam.isin(r.TEST)])},inner_cv_selected=best,inner_cv_alpha=bestalpha,
        caveat="previously inspected mountain aggregate outcomes; new temporal labels never fit. Akagi monthly/year weather sparse; hourly bars averaged 3h; reconstructed camera month/hour baseline not direct released joint probability."),indent=2))

if __name__=="__main__":main()
