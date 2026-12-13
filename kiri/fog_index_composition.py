"""V0.34 composition of standardized indices on an identical route roster.

Diagnostic arithmetic of recorded UKBMS indices, not population shares.
No missing annual index is treated as zero; species denominators are frozen
using complete index availability across all four years, not effect sizes.
"""
import numpy as np
import pandas as pd
from kiri.fog_joint_candidate import FOCUS
from kiri.fog_monitoring import YEARS

MIN_TAXA=3

def roster(wide,sites):
    q=wide[wide.site.isin(sites.site)]
    if q.duplicated(["site","sp"]).any() or sites.site.duplicated().any():
        raise ValueError("duplicate route/taxon keys")
    if not np.isfinite(q[YEARS]).all(axis=None) or (q[YEARS]<0).any(axis=None):
        raise ValueError("non-complete index input")
    counts=q.groupby("sp").site.nunique()
    return sorted(counts[counts.eq(len(sites))].index) if len(sites) else []

def stats(x):
    v=np.asarray(x,float);v=v[np.isfinite(v)]
    if not len(v):return dict(n=0,mean=None,median=None,positive=0,negative=0,zero=0)
    return dict(n=len(v),mean=float(v.mean()),median=float(np.median(v)),
        positive=int((v>1e-12).sum()),negative=int((v<-1e-12).sum()),
        zero=int((abs(v)<=1e-12).sum()))

def pair_rows(wide,sites,pairs,mode,normalize=False):
    if pd.concat([pairs.high,pairs.low]).duplicated().any():
        raise ValueError("non-disjoint pairs")
    s=sites[sites.station.isin(set(pairs.high)|set(pairs.low))].copy()
    if s.station.nunique()!=2*len(pairs) or (s.groupby("station").site.nunique()<2).any():
        raise ValueError("frozen route coverage changed")
    shared=roster(wide,s)
    out=[];support=[]
    for i,p in enumerate(pairs.itertuples(index=False)):
        a=s[s.station.isin([p.high,p.low])].copy()
        taxa=shared if mode=="global" else roster(wide,a) if mode=="pair_local" else None
        if taxa is None:raise ValueError("unknown denominator mode")
        if not set(FOCUS)<=set(taxa):raise ValueError("focal complete-index roster lost")
        r=dict(pair=i+1,taxa=len(taxa),supported=len(taxa)>=MIN_TAXA)
        support.append(r)
        if not r["supported"]:continue
        q=wide[wide.sp.isin(taxa)&wide.site.isin(a.site)].merge(
            a[["site","station","length"]],on="site",validate="many_to_one")
        if len(q)!=len(a)*len(taxa):raise ValueError("unbalanced denominator")
        if normalize:
            if not (np.isfinite(q.length)&q.length.gt(0)).all():raise ValueError("invalid route length")
            for y in YEARS:q[y]=1000*q[y]/q.length
        for phase,ys in (("early",YEARS[:2]),("late",YEARS[2:])):
            # Equal route and annual weights. The ratio is a share of the sum
            # of species mean indices, not mean route share or total abundance.
            q["index_mean"]=q[ys].mean(axis=1)
            q["log1p_mean"]=np.log1p(q[ys]).mean(axis=1)
            raw=q.groupby(["station","sp"]).index_mean.mean().unstack()
            lg=q.groupby(["station","sp"]).log1p_mean.mean().unstack()
            total=raw.sum(axis=1)
            for sp in FOCUS:
                h,l=float(raw.loc[p.high,sp]),float(raw.loc[p.low,sp])
                ht,lt=float(total.loc[p.high]),float(total.loc[p.low])
                ok=ht>0 and lt>0
                sh=h/ht-l/lt if ok else np.nan
                x=dict(pair=i+1,sp=sp,phase=phase,taxa=len(taxa),
                    raw_index_difference=h-l,
                    original_log1p_difference=float(lg.loc[p.high,sp]-lg.loc[p.low,sp]),
                    total_index_difference=ht-lt,share_difference=sh,
                    log_focal=np.nan,log_total=np.nan,log_share=np.nan,
                    positive_share_negative_raw=bool(ok and sh>1e-12 and h<l-1e-12),
                    positive_share_negative_log1p=bool(ok and sh>1e-12 and lg.loc[p.high,sp]<lg.loc[p.low,sp]-1e-12))
                if ok and h>0 and l>0:
                    lf=np.log(h)-np.log(l);ld=np.log(ht)-np.log(lt)
                    ls=np.log(h/ht)-np.log(l/lt)
                    if not np.isclose(ls,lf-ld,atol=1e-12,rtol=1e-10):
                        raise ValueError("index composition identity")
                    x.update(log_focal=float(lf),log_total=float(ld),log_share=float(ls))
                out.append(x)
    return pd.DataFrame(out),support,shared

def audit(wide,sites,pairs,mode,normalize=False):
    rows,support,shared=pair_rows(wide,sites,pairs,mode,normalize)
    summary=dict(mode=mode,per_km=normalize,pairs=len(pairs),
        paired_routes=int(sites.station.isin(set(pairs.high)|set(pairs.low)).sum()),
        common_taxa=len(shared),common_taxon_keys=shared,
        denominator_taxa_by_pair=[s["taxa"] for s in support],
        denominator_supported_pairs=sum(s["supported"] for s in support),results=[])
    for phase in ("early","late"):
        for sp,name in FOCUS.items():
            r=dict(sp=sp,species_name=name,phase=phase)
            if rows.empty:
                summary["results"].append(dict(r,status="blocked",reason="denominator_support"))
                continue
            x=rows[rows.sp.eq(sp)&rows.phase.eq(phase)]
            n=int(x.share_difference.notna().sum())
            r.update(status="tested" if n==len(pairs) else "partial_support" if n else "blocked",
                pairs_with_valid_total=n,
                positive_share_negative_raw=int(x.positive_share_negative_raw.sum()),
                positive_share_negative_log1p=int(x.positive_share_negative_log1p.sum()))
            for col in ("raw_index_difference","original_log1p_difference","total_index_difference",
                        "share_difference","log_focal","log_total","log_share"):
                r[col]=stats(x[col])
            summary["results"].append(r)
    return summary
