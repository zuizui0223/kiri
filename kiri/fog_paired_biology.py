"""Climate-paired, observed-fog recording composition; temporal holdout.
New estimand, not an individual occupancy test. No organism absence inferred.
"""
import numpy as np
import pandas as pd

MIN_RECORDS=20
MIN_PAIRS=6
MIN_FOCAL_HIST=5
MIN_FOCAL_NEW=3
MIN_DELTA=.001
OTHER="__other__"

def oriented_pairs(p,strong=False):
    if pd.concat([p.a,p.b]).duplicated().any():
        raise ValueError("station reused in climate pairing")
    a=p.early_difference.to_numpy(float);b=p.late_difference.to_numpy(float)
    if not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError("invalid weather contrast")
    good=(abs(a)>1e-12)&(abs(b)>1e-12)&(np.sign(a)==np.sign(b))
    if strong:good&=abs(a)>=.005
    q=p.loc[good].copy()
    q["high"]=np.where(q.early_difference>0,q.a,q.b)
    q["low"]=np.where(q.early_difference>0,q.b,q.a)
    q["pair_id"]=q.a+"|"+q.b
    return q

def support_pairs(p,c):
    """Keep weather pairs with sufficient group recording effort at BOTH sites.
    This is conditional on the recording process, not survey absence."""
    s=c.groupby("station").n.sum()
    return p[p.high.map(s).fillna(0).ge(MIN_RECORDS)&p.low.map(s).fillna(0).ge(MIN_RECORDS)].copy()

def matrix(p,c,classes):
    z=c.copy()
    z["label"]=z.sp.where(z.sp.isin(classes),OTHER)
    m=z.groupby(["station","label"]).n.sum().unstack(fill_value=0)
    m=m.reindex(columns=list(classes)+[OTHER],fill_value=0)
    a=m.reindex(p.high).to_numpy(float)
    b=m.reindex(p.low).to_numpy(float)
    if not np.isfinite(a).all() or not np.isfinite(b).all() or (a.sum(axis=1)<MIN_RECORDS).any() or (b.sum(axis=1)<MIN_RECORDS).any():
        raise ValueError("pair lacks recording support")
    delta=a/a.sum(axis=1)[:,None]-b/b.sum(axis=1)[:,None]
    informative=(a[:,:-1]+b[:,:-1])>0
    return delta,informative

def validate_counts(c):
    if c.duplicated(["station","sp"]).any():raise ValueError("duplicate station species")
    n=c.n.to_numpy(float)
    if not np.isfinite(n).all() or (n<=0).any() or (n!=np.floor(n)).any():
        raise ValueError("invalid counts")

def one(p,hist,new,candidates):
    validate_counts(hist);validate_counts(new)
    ph=support_pairs(p,hist);pn=support_pairs(p,new)
    same=ph[ph.pair_id.isin(pn.pair_id)].copy()
    r=dict(status="blocked",reason="",weather_pairs=len(p),historical_pairs=len(ph),
        new_pairs=len(pn),common_pairs=len(same),
        historical_records=int(hist.n.sum()),new_records=int(new.n.sum()),
        historical_species=int(hist.sp.nunique()),new_species=int(new.sp.nunique()))
    if len(ph)<MIN_PAIRS:return dict(r,reason="insufficient_historical_pair_support"),[]
    # Classes fixed from historical observations only. New-period missing
    # species remain zero record share, never an ecological absence.
    h=hist[hist.station.isin(pd.concat([ph.high,ph.low]))]
    st_to_pair={k:v for k,v in zip(pd.concat([ph.high,ph.low]),pd.concat([ph.pair_id,ph.pair_id]))}
    h=h.assign(pair_id=h.station.map(st_to_pair))
    f=h.groupby("sp").agg(n=("n","sum"),pairs=("pair_id","nunique"))
    classes=sorted(f.index[(f.n>=15)&(f.pairs>=MIN_FOCAL_HIST)])
    r["modeled_species"]=len(classes)
    if len(classes)<3 or OTHER in classes:return dict(r,reason="insufficient_training_species"),[]
    d0,i0=matrix(ph,hist,classes)
    # Old biology is reused from a fixed snapshot; report effect independent of
    # any filtering on 2026 focal species. Temporal evaluation uses common
    # paired geography, not new locations or independent observers.
    if len(same)<MIN_PAIRS:return dict(r,reason="insufficient_common_temporal_pairs"),[]
    x0,m0=matrix(same,hist,classes)
    x1,m1=matrix(same,new,classes)
    # Community projection uses named classes only, not pooled OTHER.
    v=d0[:,:-1].mean(axis=0)
    norm=float(np.linalg.norm(v))
    if norm<=1e-12:return dict(r,reason="zero_historical_contrast"),[]
    proj=x1[:,:-1]@(v/norm)
    yy=x1[:,:-1].mean(axis=0)
    cos=float(v@yy/(norm*np.linalg.norm(yy))) if np.linalg.norm(yy)>1e-12 else None
    r.update(status="tested",reason="",historical_norm=norm,
        new_mean_projection=float(proj.mean()),new_median_projection=float(np.median(proj)),
        new_pairs_positive=int((proj>0).sum()),new_cosine=cos,
        temporal_community_concordance=bool(proj.mean()>0 and np.median(proj)>0 and (proj>0).sum()>len(proj)/2))
    rows=[]
    for i,sp in enumerate(classes):
        a=float(x0[:,i].mean());b=float(x1[:,i].mean())
        n0=int(m0[:,i].sum());n1=int(m1[:,i].sum())
        # Within focal-informative pairs, require a strict majority in the
        # same direction in each period. Exact zero differences are not votes.
        pos0=int((x0[:,i]>0).sum());neg0=int((x0[:,i]<0).sum())
        pos1=int((x1[:,i]>0).sum());neg1=int((x1[:,i]<0).sum())
        sign=1 if min(a,b)>=MIN_DELTA else -1 if max(a,b)<=-MIN_DELTA else 0
        support=n0>=MIN_FOCAL_HIST and n1>=MIN_FOCAL_NEW
        concordant=bool(support and sign and
            (pos0>n0/2 and pos1>n1/2 if sign==1 else neg0>n0/2 and neg1>n1/2))
        rows.append(dict(sp=sp,old_candidate=bool(sp in candidates),
            historical_mean_share_difference=a,new_mean_share_difference=b,
            historical_informative_pairs=n0,new_informative_pairs=n1,
            historical_positive_pairs=pos0,historical_negative_pairs=neg0,
            new_positive_pairs=pos1,new_negative_pairs=neg1,
            enough_focal_support=bool(support),direction=sign,
            replicated_pair_share_signal=bool(concordant and r["temporal_community_concordance"])))
    return r,rows
