"""V0.35: identify the sign of a focal index share under unknown taxon scales.

For nonnegative endpoint means H,L and positive common taxon weights w,
sign(w_i H_i / (w.H) - w_i L_i / (w.L)) =
sign(sum_j w_j (H_i L_j - L_i H_j)).
The focal term is zero. Mixed competitor signs permit either share sign
under arbitrary positive reweighting. This is conditional on the observed
index vectors, not an ecological effect or a model of actual scale errors.
"""
import numpy as np
import pandas as pd
from kiri.fog_index_composition import roster,stats,MIN_TAXA
from kiri.fog_joint_candidate import FOCUS
from kiri.fog_monitoring import YEARS

TOL=1e-12

def sign(x):
    return 1 if x>TOL else -1 if x<-TOL else 0

def share(h,l,i,w):
    ht=float(w@h);lt=float(w@l)
    if ht<=0 or lt<=0:return None
    return float(w[i]*h[i]/ht-w[i]*l[i]/lt)

def classify(h,l,i):
    h=np.asarray(h,float);l=np.asarray(l,float)
    if h.shape!=l.shape or h.ndim!=1 or not (np.isfinite(h)&np.isfinite(l)&(h>=0)&(l>=0)).all():
        raise ValueError("invalid index vectors")
    if h.sum()<=0 or l.sum()<=0:return "undefined",0,0
    # Scale each competitor independently for stable, unit-invariant sign
    # calculation; these normalized terms are NOT the weighted share.
    m=np.maximum(h,l)
    u=np.divide(h,m,out=np.zeros_like(h),where=m>0)
    v=np.divide(l,m,out=np.zeros_like(l),where=m>0)
    d=u[i]*v-v[i]*u
    d=np.delete(d,i)
    pos=int((d>TOL).sum());neg=int((d<-TOL).sum())
    return ("scale_dependent" if pos and neg else
            "invariant_positive" if pos else
            "invariant_negative" if neg else "invariant_tie"),pos,neg

def evaluate(wide,sites,pairs,normalize=False):
    if pd.concat([pairs.high,pairs.low]).duplicated().any():raise ValueError("non-disjoint pairs")
    s=sites[sites.station.isin(set(pairs.high)|set(pairs.low))].copy()
    if s.station.nunique()!=2*len(pairs) or (s.groupby("station").site.nunique()<2).any():
        raise ValueError("frozen route support")
    rows=[]
    denominators=[]
    for k,p in enumerate(pairs.itertuples(index=False)):
        a=s[s.station.isin([p.high,p.low])].copy()
        taxa=roster(wide,a)
        denominators.append(len(taxa))
        if len(taxa)<MIN_TAXA or not set(FOCUS)<=set(taxa):raise ValueError("V0.34 denominator support changed")
        q=wide[wide.site.isin(a.site)&wide.sp.isin(taxa)].merge(a[["site","station","length"]],on="site",validate="many_to_one")
        if len(q)!=len(a)*len(taxa):raise ValueError("unbalanced route roster")
        if normalize:
            if not (np.isfinite(q.length)&q.length.gt(0)).all():raise ValueError("route length")
            for y in YEARS:q[y]=1000*q[y]/q.length
        means={}
        for phase,ys in (("early",YEARS[:2]),("late",YEARS[2:])):
            q["index_mean"]=q[ys].mean(axis=1)
            raw=q.groupby(["station","sp"]).index_mean.mean().unstack().reindex(columns=taxa)
            h=raw.loc[p.high].to_numpy(float);l=raw.loc[p.low].to_numpy(float)
            means[phase]=(h,l)
        he,le=means["early"]
        # Fixed early-period endpoint-balanced reference scale, held in
        # both periods. Do not invent a scale for a zero early mean.
        early_scale=(he+le)/2
        weights=1/early_scale if (early_scale>0).all() else None
        for phase,(h,l) in means.items():
            for sp in FOCUS:
                i=taxa.index(sp)
                classification,pos,neg=classify(h,l,i)
                original=share(h,l,i,np.ones(len(taxa)))
                scaled=share(h,l,i,weights) if weights is not None else None
                if original is not None:
                    expected={"invariant_positive":1,"invariant_negative":-1,"invariant_tie":0}.get(classification)
                    if expected is not None and sign(original) not in (0,expected):
                        raise ValueError("scale classification contradicts original share")
                # Delete one non-focal competitor at a time, but keep >=3
                # taxa, preserving the original denominator-support rule.
                loo=[]
                if len(taxa)>MIN_TAXA:
                    for j in range(len(taxa)):
                        if j==i:continue
                        w=np.ones(len(taxa));w[j]=0
                        x=share(h,l,i,w)
                        if x is not None:loo.append(x)
                delta=float(h[i]-l[i])
                raw_reversal=original is not None and sign(original)==1 and delta<0
                scaled_reversal=scaled is not None and sign(scaled)==1 and delta<0
                rows.append(dict(pair=k+1,sp=sp,phase=phase,taxa=len(taxa),
                    classification=classification,competitors_positive=pos,competitors_negative=neg,
                    raw_difference=delta,original_share=original,early_scaled_share=scaled,
                    original_positive_share_negative_index=bool(raw_reversal),
                    scaled_positive_share_negative_index=bool(scaled_reversal),
                    scale_invariant_reversal=bool(raw_reversal and classification=="invariant_positive"),
                    loo_evaluated=len(loo),
                    loo_any_sign_change=bool(loo and original is not None and any(sign(v)!=sign(original) for v in loo)),
                    loo_min=min(loo) if loo else None,loo_max=max(loo) if loo else None))
    d=pd.DataFrame(rows)
    if len(d)!=len(pairs)*len(FOCUS)*2:raise ValueError("focal pair phase keys")
    results=[]
    for sp,name in FOCUS.items():
        x=d[d.sp.eq(sp)]
        a=x[x.phase.eq("early")].set_index("pair");b=x[x.phase.eq("late")].set_index("pair")
        if not a.index.equals(b.index):raise ValueError("phase keys")
        r=dict(sp=sp,species_name=name,
            original_reversal_both_periods=int((a.original_positive_share_negative_index&b.original_positive_share_negative_index).sum()),
            scaled_reversal_both_periods=int((a.scaled_positive_share_negative_index&b.scaled_positive_share_negative_index).sum()),
            scale_invariant_reversal_both_periods=int((a.scale_invariant_reversal&b.scale_invariant_reversal).sum()),
            phases=[])
        for phase,g in x.groupby("phase",sort=True):
            r["phases"].append(dict(phase=phase,pairs=len(g),
                classification={str(k):int(v) for k,v in g.classification.value_counts().items()},
                original_share=stats(g.original_share),early_scaled_share=stats(g.early_scaled_share),
                original_reversals=int(g.original_positive_share_negative_index.sum()),
                scaled_reversals=int(g.scaled_positive_share_negative_index.sum()),
                invariant_reversals=int(g.scale_invariant_reversal.sum()),
                loo_testable_pairs=int(g.loo_evaluated.gt(0).sum()),
                loo_any_sign_change_pairs=int(g.loo_any_sign_change.sum())))
        results.append(r)
    return dict(per_km=normalize,pairs=len(pairs),denominator_taxa_by_pair=denominators,results=results)
