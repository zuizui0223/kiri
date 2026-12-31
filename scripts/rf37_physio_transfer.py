"""RF37C measured physiology transfer pilot (Moorea -> Japan).
70+ populations not implied: same-name taxa, recorded foreign physiology;
no climatology or climatological frequency change. No actual carbon flux.
"""
import json,hashlib,io,re
from pathlib import Path
import requests,pandas as pd,numpy as np
import rf37_fern_traits as r
from scipy.special import logsumexp
O=Path("rf37c");O.mkdir(exist_ok=True)
meta=requests.get("https://api.figshare.com/v2/articles/14184572",timeout=60);meta.raise_for_status();meta=meta.json()
data={}
for name in ["filmy_dt.csv","filmy_light_curves.csv"]:
    f=next(x for x in meta["files"] if x["name"]==name)
    q=requests.get(f["download_url"],timeout=90);q.raise_for_status()
    assert hashlib.md5(q.content).hexdigest()==f["computed_md5"]
    data[name]=pd.read_csv(io.BytesIO(q.content))
dt=data["filmy_dt.csv"];light=data["filmy_light_curves.csv"]
print("DT raw labels",dt[["salt","dry_time","generation","dataset"]].drop_duplicates().to_string(index=False),flush=True)
print("LIGHT labels",light[["generation","condition","outlier"]].drop_duplicates().to_string(index=False),flush=True)
# Source experiment's common 2-day -86 MPa magnesium nitrate treatment;
# estimate 48h recovery relative to pre-treatment Fv/Fm.
salt=dt.salt.astype(str).str.lower().str.replace(r"[^a-z0-9]","",regex=True)
dur=dt.dry_time.astype(str).str.strip().str.lower()
dur2=dur.str.fullmatch(r"2(?:\.0)?(?:\s*(?:d|day|days))?")
dur2 |= dur.str.fullmatch(r"48(?:\.0)?\s*(?:h|hr|hrs|hour|hours)")
mask=salt.str.contains(r"mg|magnesium",regex=True)&dur2&dt.generation.astype(str).str.lower().str.contains("spor")
q=dt[mask].copy()
q["pre"]=pd.to_numeric(q.yield_pre,errors="coerce");q["post"]=pd.to_numeric(q.yield_48hr,errors="coerce")
q=q[q.pre.between(.01,1)&q.post.between(0,1)]
q["recovery"]=q.post/q.pre
recovery=q.groupby("species").recovery.agg(["mean","std","count"]).rename(columns={"mean":"recovery_mean","std":"recovery_sd","count":"recovery_n"})
# Direct maximum observed ETR per run; not fitted ETRmax or net carbon assimilation.
l=light[light.generation.astype(str).str.lower().str.contains("spor")].copy()
# Exclude author-flagged outliers; retain only explicitly unflagged, or missing flag.
print("outlier labels",l.outlier.value_counts(dropna=False).to_dict(),flush=True)
l=l[l.outlier.isna()|l.outlier.astype(str).str.lower().isin(["false","f","0","0.0","no"])]
l["etr"]=pd.to_numeric(l.etr,errors="coerce");l=l[l.etr>=0]
L=l.groupby(["species","individual","light_id"]).etr.max().groupby("species").agg(["mean","std","count"]).rename(columns={"mean":"etr_observed_max","std":"etr_sd","count":"etr_n"})
T=recovery.join(L,how="outer")
T.to_csv(O/"source_sporophyte_summary.csv")
print("source summaries",T.to_string(),flush=True)
g,c,traits=r.prepare()
t=traits.join(T).dropna(subset=["recovery_mean","etr_observed_max"])
t=t[(t.recovery_n>=3)&(t.etr_n>=3)]
t.to_csv(O/"japan_exact_measured_trait_overlap.csv")
print("complete matched species",len(t),t.index.tolist(),flush=True)
decision={"source":"10.6084/m9.figshare.14184572","source_population":"Moorea, French Polynesia","exact_name_only":True,"transfer_exploratory":True,"complete_source_taxa":len(t),"product_modified":False}
if len(t)<4:
    decision["result"]="insufficient exact measured taxa";(O/"decision.json").write_text(json.dumps(decision,indent=2));sys_exit=0
else:
    try:
        g,I,J=r.choices(g,c,t,.30)
    except AssertionError:
        decision["result"]="fewer than 100 usable local matched choices";(O/"decision.json").write_text(json.dumps(decision,indent=2));raise SystemExit(0)
    b=g.block.to_numpy()[I[:,0]];gen=np.array([x.split("_")[0] for x in t.index])[J]
    print("choice supports",len(I),len(set(J)),len(set(gen)),len(set(b)),flush=True)
    decision.update({"choice_sets":len(I),"species":len(set(J)),"genera":len(set(gen)),"blocks":len(set(b))})
    if len(set(J))<4 or len(set(gen))<3:
        decision["result"]="insufficient recorded Japanese mountain species for a comparative model"
    else:
        # Source traits standardized across measured species before outcome scoring.
        # Source measurement is separate from habitat data. Strong ridge fixed.
        for z in ["recovery_mean","etr_observed_max"]:
            t[z]=(t[z]-t[z].mean())/(t[z].std()+1e-8)
        arms={"base":(r.BASE,[]),"annual":(r.BASE+r.A,[]),"timing":(r.BASE+r.A+r.S+r.H+r.D,[]),
              "annual_physiology":(r.BASE+r.A,r.BASE+r.A),
              "timing_physiology":(r.BASE+r.A+r.S+r.H+r.D,r.BASE+r.A+r.S+r.H+r.D)}
        rows=[]
        for heldout in ["region","genus"]:
            groups=b if heldout=="region" else gen
            from sklearn.model_selection import GroupKFold
            fs=GroupKFold(min(5,len(set(groups)))).split(I,groups=groups)
            pred={m:np.full(len(J),np.nan) for m in arms};rank={m:np.full(len(J),np.nan) for m in arms}
            for tr,te in fs:
                assert not set(groups[tr])&set(groups[te])
                for m,(cols,inter) in arms.items():
                    z=r.StandardScaler().fit(g.iloc[np.unique(I[tr])][cols]).transform(g[cols])[I]
                    z=z-z[:,[0]]
                    if inter:
                        x=z[:,:,[cols.index(a) for a in inter]]
                        v=t[["recovery_mean","etr_observed_max"]].to_numpy()[J]
                        z=np.concatenate([z,(x[:,:,:,None]*v[:,None,None,:]).reshape(len(J),4,-1)],axis=-1)
                    co=r.fit(z[tr],r.weights(J[tr]));u=z[te]@co
                    pred[m][te]=logsumexp(u,axis=1);rank[m][te]=((u[:,1:]<0)+.5*(u[:,1:]==0)).mean(1)
            ok=np.isfinite(pred["base"]);w=r.weights(J[ok])
            for m in arms:
                rows.append(dict(heldout=heldout,arm=m,species=len(set(J[ok])),sets=ok.sum(),nll=w@pred[m][ok],rank=w@rank[m][ok]))
        pd.DataFrame(rows).to_csv(O/"pilot_scores.csv",index=False)
        print(pd.DataFrame(rows).to_string(index=False),flush=True)
        decision["result"]="exploratory external physiology pilot only"
    (O/"decision.json").write_text(json.dumps(decision,indent=2))
