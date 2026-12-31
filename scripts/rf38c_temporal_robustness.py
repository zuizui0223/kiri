"""RF38C frozen-weather robustness: random tie-breaking and exact
analysis-period fog/rain marginal preservation. Also audit score support.
"""
import hashlib,json,glob
from pathlib import Path
import numpy as np,pandas as pd
import rf38_temporal_fern as r
O=Path("rf38c");O.mkdir(exist_ok=True)
def allocate(scores,hours,f):
    a=np.zeros(len(hours),bool)
    # Deterministic per-series pseudorandom tie-break independent of plant data.
    seed=int.from_bytes(hashlib.sha256(scores.tobytes()).digest()[:8],"little")
    rng=np.random.default_rng(seed)
    for hr in range(0,24,3):
        idx=np.flatnonzero(hours==hr);n=int(np.rint(len(idx)*f[hr//3]))
        if n:a[idx[np.lexsort((rng.random(len(idx)),scores[idx]))[-n:]]]=True
        assert abs(a[idx].sum()-len(idx)*f[hr//3])<=.500001
    return a
def shuffle(fog,hour,win,rain,rng):
    out=fog.copy()
    for w in np.unique(win):
        ids=np.flatnonzero(win==w);warm=np.zeros(len(win),bool);warm[ids[:16]]=True
        for h in range(0,24,3):
            for dr in (False,True):
                for spin in (False,True):
                    a=np.flatnonzero((win==w)&(hour==h)&(rain==dr)&(warm==spin))
                    out[a]=rng.permutation(fog[a]);assert out[a].sum()==fog[a].sum()
    return out
def main():
    G=pd.read_csv("prep/grids.csv");S=pd.read_csv("prep/schedule.csv");P=pd.read_csv("prep/sites.csv")
    T=pd.read_csv("prep/traits.csv",index_col=0);a=np.load("prep/choices.npz");I=a["I"];J=a["J"]
    X=np.full((len(S),len(P),6),np.nan,np.float32);seen=[]
    for f in glob.glob("allwx/**/wx-*.npz",recursive=True):
        q=np.load(f);idx=q["idx"];assert not set(idx)&set(seen);seen.extend(idx);X[idx]=q["X"]
    assert len(seen)==len(S) and np.isfinite(X).all()
    hours=S.hour.to_numpy();win=S.window.to_numpy()
    audit=[]
    for j,row in enumerate(P.itertuples()):
        score=X[:,j,0];f=np.array([getattr(row,f"f{k}") for k in range(8)])
        q=r.allocation(score,hours,f);a=allocate(score,hours,f)
        ties=0
        for h in range(0,24,3):
            x=score[hours==h];n=int(np.rint(len(x)*f[h//3]))
            if 0<n<len(x):
                v=np.sort(x);ties+=int(v[-n]==v[-n-1])
        audit.append(dict(site=j,cutoff_tied_hour_bins=ties,changed_slots=int((a!=q).sum()),
                          assigned_fog=int(a.sum()),assigned_zero_score=int((a&(score==0)).sum())))
    A=pd.DataFrame(audit);A.to_csv(O/"tie_audit.csv",index=False)
    print("TIE AUDIT",A.sum().to_dict(),"sites",len(A),flush=True)
    r.allocation=allocate;r.permute=shuffle
    D=r.summarize(P,S,X);D.to_csv(O/"stratum_metrics.csv",index=False)
    cols=D.columns.difference(["site","k","weight"])
    g=D[cols].multiply(D.weight,axis=0).assign(k=D.k).groupby("k").sum()
    H=G.merge(g,on="k",how="left",sort=False,validate="1:1")
    assert np.array_equal(H.k,G.k) and H[cols].notna().all().all()
    H.to_csv(O/"regional_metrics.csv",index=False)
    R=pd.DataFrame(r.evaluate(H,I,J,T,""));R.to_csv(O/"scores.csv",index=False)
    print(R.round(5).to_string(index=False),flush=True)
    (O/"decision.json").write_text(json.dumps({"source_run":52945875238,"same_weather_and_choice_sets":True,"tie_hours":int(A.cutoff_tied_hour_bins.sum()),"changed_slots":int(A.changed_slots.sum()),"assigned_zero_score":int(A.assigned_zero_score.sum()),"assigned_fog":int(A.assigned_fog.sum()),"product_modified":False,"limitations":"Reconstructed fog, not observed fog or measured leaf hydration; exact reconstruction only up to integer hourly-frequency rounding, 20km biological occurrences, trait categories not physiological measurements."},indent=2))
if __name__=="__main__":main()
