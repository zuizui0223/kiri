"""Sensitivity audit of the frozen V0.14 panel; no new candidate discovery."""
import itertools
import numpy as np
import pandas as pd
from kiri.fog_paired_biology import oriented_pairs,support_pairs,matrix,one,MIN_DELTA

def audit(p,hist,new,old):
    r,rows=one(p,hist,new,set())
    if r["status"]!="tested":raise ValueError("original panel no longer testable")
    fresh=pd.DataFrame(rows)
    if set(fresh.sp)!=set(old.sp) or len(fresh)!=len(old):raise ValueError("species family changed")
    d=fresh.merge(old[["sp","historical_mean_share_difference","new_mean_share_difference","replicated_pair_share_signal"]],on="sp",suffixes=("","_prior"),validate="one_to_one")
    for c in ["historical_mean_share_difference","new_mean_share_difference"]:
        if not np.allclose(d[c],d[c+"_prior"],atol=1e-11,rtol=1e-9):raise ValueError("frozen effect mismatch")
    if not d.replicated_pair_share_signal.eq(d.replicated_pair_share_signal_prior).all():raise ValueError("candidate roster mismatch")
    classes=fresh.sp.tolist()
    ph=support_pairs(p,hist);pn=support_pairs(p,new)
    same=ph[ph.pair_id.isin(pn.pair_id)]
    if len(same)!=6 or len(ph)!=7 or len(classes)!=122 or int(fresh.replicated_pair_share_signal.sum())!=20:raise ValueError("V0.14 denominator changed")
    xh,_=matrix(ph,hist,classes);x0,i0=matrix(same,hist,classes);x1,i1=matrix(same,new,classes)
    xh=xh[:,:-1];x0=x0[:,:-1];x1=x1[:,:-1]
    v=xh.mean(axis=0);u=v/np.linalg.norm(v)
    proj=x1@u
    # Rebuild the historical vector excluding the geography being predicted.
    cross=[]
    for j,k in enumerate(same.pair_id):
        vj=xh[ph.pair_id.ne(k).to_numpy()].mean(axis=0)
        if np.linalg.norm(vj)<=1e-12:raise ValueError("zero left-out historical vector")
        cross.append(float(x1[j]@(vj/np.linalg.norm(vj))))
    cross=np.array(cross)
    # Six pairs => 64 sign flips. Exchangeability is NOT guaranteed; report
    # a finite symmetry reference, not a randomization p-value.
    refs=[];candidate_counts=[]
    direction=fresh.direction.to_numpy(int)
    hmean=x0.mean(axis=0)
    n0=i0.sum(axis=0);n1=i1.sum(axis=0)
    for sign in itertools.product([-1.,1.],repeat=len(same)):
        sign=np.array(sign)
        a=x1*sign[:,None];s=proj*sign
        refs.append(float(s.mean()))
        v1=a.mean(axis=0)
        dr=np.where((hmean>=MIN_DELTA)&(v1>=MIN_DELTA),1,np.where((hmean<=-MIN_DELTA)&(v1<=-MIN_DELTA),-1,0))
        votes0=(x0*dr>0).sum(axis=0);votes1=(a*dr>0).sum(axis=0)
        ok=(n0>=5)&(n1>=3)&(dr!=0)&(votes0>n0/2)&(votes1>n1/2)
        gate=s.mean()>0 and np.median(s)>0 and (s>0).sum()>len(s)/2
        candidate_counts.append(int(ok.sum()) if gate else 0)
    cand=fresh[fresh.replicated_pair_share_signal].copy()
    stats=[]
    for i,z in enumerate(classes):
        if not fresh.replicated_pair_share_signal.iloc[i]:continue
        dr=direction[i]
        h=(x0[:,i].sum()-x0[:,i])/(len(x0)-1)
        n=(x1[:,i].sum()-x1[:,i])/(len(x1)-1)
        stats.append(dict(sp=z,direction=int(dr),historical_min_oriented_loo=float(np.min(dr*h)),
            new_min_oriented_loo=float(np.min(dr*n)),
            all_loo_same_sign=bool((dr*h>0).all() and (dr*n>0).all()),
            all_loo_meet_magnitude=bool((dr*h>=MIN_DELTA).all() and (dr*n>=MIN_DELTA).all())))
    a=pd.DataFrame(stats)
    s=dict(status="frozen_panel_sensitivity_not_causal_inference",historical_pairs=len(ph),common_pairs=len(same),
        modeled_species=len(classes),original_signals=len(cand),
        original_mean_projection=float(proj.mean()),original_positive_pairs=int((proj>0).sum()),
        leave_pair_out_mean_projection=float(cross.mean()),leave_pair_out_positive_pairs=int((cross>0).sum()),
        leave_pair_out_median_projection=float(np.median(cross)),
        candidates_all_loo_same_sign=int(a.all_loo_same_sign.sum()),
        candidates_all_loo_meet_magnitude=int(a.all_loo_meet_magnitude.sum()),
        sign_flip_configurations=len(refs),
        sign_flip_reference_projection_ge_observed=int((np.array(refs)>=proj.mean()-1e-12).sum()),
        sign_flip_reference_candidate_count_ge_observed=int((np.array(candidate_counts)>=len(cand)).sum()),
        warning="Same weather and biology as V0.14, not independent validation. Leave-pair-out historical vector uses fixed historical class roster and shared selected geography. Sign swaps are an illustrative symmetry reference, not inferential p-values: sites differ in habitat, accessibility and recording effort. No species-site data exported.")
    return s,a
