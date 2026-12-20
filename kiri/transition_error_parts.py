"""Exact signed joint-frequency error accounting; not a calibration method."""
import numpy as np

def decompose(p,s,y,r):
    """p: first-slot marginal, s: conditional future all-positive probability,
    y: observed first-slot state, r: observed future all-positive indicator.

    Replacing the first marginal with its outcome is a descriptive oracle.
    The symmetric split averages the two orders of replacing factors; neither
    split identifies a causal mechanism or an independent error component.
    """
    p,s,y,r=[np.asarray(x,float) for x in (p,s,y,r)]
    if p.ndim!=1 or not len(p) or not (p.shape==s.shape==y.shape==r.shape):
        raise ValueError("factor shape")
    if any(not np.isfinite(a).all() for a in (p,s,y,r)) or any(((a<0)|(a>1)).any() for a in (p,s)) or not np.isin(y,[0,1]).all() or not np.isin(r,[0,1]).all():
        raise ValueError("invalid factors")
    joint=p*s;yjoint=y*r
    first=(p-y)*s;second=y*(s-r)
    first_sym=.5*(p-y)*(s+r);second_sym=.5*(p+y)*(s-r)
    if not np.allclose(first+second,joint-yjoint,atol=1e-12,rtol=0) or not np.allclose(first_sym+second_sym,joint-yjoint,atol=1e-12,rtol=0):
        raise RuntimeError("decomposition identity")
    return dict(joint_prediction=joint,joint_observed=yjoint,initial_term=first,continuation_term=second,
                initial_symmetric=first_sym,continuation_symmetric=second_sym,
                observed_start_oracle=y*s)

def weighted_summary(p,s,y,r):
    q=decompose(p,s,y,r)
    n=int(np.sum(y));mass=float(np.sum(p))
    return dict(n=len(p),observed_start_count=n,observed_joint_count=int(q["joint_observed"].sum()),
        mean_initial_prediction=float(np.mean(p)),observed_initial_fraction=float(np.mean(y)),
        predicted_continuation_given_model_start=float(q["joint_prediction"].sum()/mass) if mass>0 else None,
        predicted_continuation_given_observed_start=float(q["observed_start_oracle"].sum()/n) if n else None,
        observed_continuation_given_observed_start=float(q["joint_observed"].sum()/n) if n else None,
        means={k:float(np.mean(v)) for k,v in q.items()},
        signed_joint_error=float(np.mean(q["joint_prediction"]-q["joint_observed"])))
