"""Recording frequency on the exact previous observer-string pair support.

Denominator = distinct insect recorder-days. Not true sampling effort or
population abundance; group-day inclusion can depend on species and behavior.
"""
import numpy as np
import pandas as pd
from kiri.fog_paired_biology import support_pairs,validate_counts,MIN_PAIRS,MIN_FOCAL_HIST,MIN_FOCAL_NEW
MIN_DAYS=10

def validate_days(c,e):
    validate_counts(c)
    if e.station.duplicated().any() or not (e.days.gt(0)&np.isfinite(e.days)&e.days.eq(np.floor(e.days))).all():
        raise ValueError("invalid recorder-days")
    t=c.groupby("station").n.sum()
    q=e.set_index("station").days
    if set(t.index)!=set(q.index) or (t<q.reindex(t.index)).any():
        raise ValueError("group count vs day denominator")
    if (c.n>c.station.map(q)).any():
        raise ValueError("focal incidences exceed recorder-days")

def pair_values(p,c,e,sp):
    q=c[c.sp.eq(sp)].set_index("station").n
    total=c.groupby("station").n.sum()
    days=e.set_index("station").days
    def get(ids):
        a=q.reindex(ids,fill_value=0).to_numpy(float)
        b=total.reindex(ids).to_numpy(float)
        d=days.reindex(ids).to_numpy(float)
        if not np.isfinite(b+d).all() or (d<=0).any() or (b<=0).any():
            raise ValueError("missing group denominator")
        return a,b,d
    h,ht,hd=get(p.high);l,lt,ld=get(p.low)
    return h/ht-l/lt,h/hd-l/ld,(h+l)>0,ht/hd-lt/ld,h,l,ht,lt,hd,ld

def summarize(x,informative,direction):
    x=np.asarray(x,float)
    if len(x)==0:
        return dict(mean=None,median=None,positive=0,negative=0,informative=0,
                    aligned_votes=0,aligned_mean=False,majority=False,all_pair_deletion_aligned=False)
    n=int(informative.sum())
    votes=int((direction*x>1e-12).sum())
    loo=[float(np.delete(x,i).mean()) for i in range(len(x))] if len(x)>1 else []
    return dict(mean=float(x.mean()),median=float(np.median(x)),positive=int((x>1e-12).sum()),
        negative=int((x<-1e-12).sum()),informative=n,aligned_votes=votes,
        aligned_mean=bool(direction*x.mean()>1e-12),majority=bool(n and votes>n/2),
        all_pair_deletion_aligned=bool(loo and all(direction*v>1e-12 for v in loo)))

def evaluate(p,hist,all_new,subset,h_days,n_days,prior):
    # Reconstruct EXACT V0.25 common historical / all-new / unseen-recorder pairs.
    for c in (hist,all_new,subset):validate_counts(c)
    validate_days(hist,h_days);validate_days(subset,n_days)
    a=support_pairs(p,hist)
    b=support_pairs(p,all_new);d=support_pairs(p,subset)
    base=a[a.pair_id.isin(b.pair_id)&a.pair_id.isin(d.pair_id)].copy()
    h=h_days.set_index("station").days;n=n_days.set_index("station").days
    use=base[base.high.map(h).ge(MIN_DAYS)&base.low.map(h).ge(MIN_DAYS)&
             base.high.map(n).ge(MIN_DAYS)&base.low.map(n).ge(MIN_DAYS)].copy()
    if len(base)<MIN_PAIRS:raise ValueError("prior community support lost")
    rows=[]
    for r in prior.itertuples(index=False):
        dr=int(r.original_direction);sp=str(r.sp)
        if dr not in (-1,1):raise ValueError("invalid frozen direction")
        hv=pair_values(base,hist,h_days,sp);nv=pair_values(base,subset,n_days,sp)
        if not np.isclose(hv[0].mean(),r.historical_mean,atol=1e-10,rtol=1e-8) or not np.isclose(nv[0].mean(),r.subset_mean,atol=1e-10,rtol=1e-8):
            raise ValueError("V0.25 candidate mean replay")
        if int(hv[2].sum())!=int(r.historical_informative_pairs) or int(nv[2].sum())!=int(r.subset_informative_pairs):
            raise ValueError("V0.25 focal support replay")
        q=dict(sp=sp,species_name=r.species_name,original_direction=dr,
            prior_pairs=len(base),day_supported_pairs=len(use),
            status="blocked" if len(use)<MIN_PAIRS else "partial_support" if len(use)<len(base) else "tested")
        if len(use)<MIN_PAIRS:
            rows.append(q);continue
        hv=pair_values(use,hist,h_days,sp);nv=pair_values(use,subset,n_days,sp)
        for phase,v in (("historical",hv),("new_string",nv)):
            delta,rate,inform,rich,hc,lc,ht,lt,hd,ld=v
            # Positive-focal log identity only, no pseudocount.
            valid=(hc>0)&(lc>0)
            if valid.any():
                x=np.log(hc[valid]/ht[valid])-np.log(lc[valid]/lt[valid])
                y=np.log(hc[valid]/hd[valid])-np.log(lc[valid]/ld[valid])
                z=np.log(ht[valid]/hd[valid])-np.log(lt[valid]/ld[valid])
                if not np.allclose(x,y-z,atol=1e-12,rtol=1e-10):raise ValueError("log decomposition")
                log_result=dict(pairs=int(valid.sum()),share=float(x.mean()),focal=float(y.mean()),denominator=float(z.mean()))
            else:log_result=None
            q[phase]=dict(share=summarize(delta,inform,dr),frequency=summarize(rate,inform,dr),
                group_incidence_per_day=summarize(rich,np.ones(len(rich),bool),dr),
                same_pair_share_aligned_frequency_opposite=int(((dr*delta>1e-12)&(dr*rate<-1e-12)).sum()),
                log_decomposition=log_result)
        hs=q["historical"]["frequency"];ns=q["new_string"]["frequency"]
        focal_support=hs["informative"]>=MIN_FOCAL_HIST and ns["informative"]>=MIN_FOCAL_NEW
        q["frequency_focal_support"]=bool(focal_support)
        q["frequency_direction_retained"]=bool(q["status"]=="tested" and focal_support and hs["aligned_mean"] and ns["aligned_mean"] and hs["majority"] and ns["majority"])
        q["all_pair_deletion_direction_retained"]=bool(q["frequency_direction_retained"] and hs["all_pair_deletion_aligned"] and ns["all_pair_deletion_aligned"])
        rows.append(q)
    return rows,dict(prior_pairs=len(base),day_supported_pairs=len(use),candidate_rows=len(rows),
        full_support_rows=sum(r["status"]=="tested" for r in rows),
        frequency_retained=sum(bool(r.get("frequency_direction_retained")) for r in rows),
        all_pair_deletion_retained=sum(bool(r.get("all_pair_deletion_direction_retained")) for r in rows))
