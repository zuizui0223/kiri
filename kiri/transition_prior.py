"""Fixed source-prior odds correction for temporal transfer diagnostics.

A prior shift is only justified if class-conditional score distributions
transfer. Here it is a predeclared sensitivity, not an estimated target prior.
"""
import numpy as np
from scipy.special import expit,logit

def prior_offset(source,target):
    if not (0<source<1 and 0<target<1):raise ValueError("nondegenerate priors required")
    return float(logit(target)-logit(source))

def shift_odds(p,offset):
    a=np.asarray(p,float)
    if not np.isfinite(a).all() or np.any((a<0)|(a>1)) or not np.isfinite(offset):raise ValueError("invalid probability/offset")
    # Preserve exact structural zeros and ones, avoid clipping rare probabilities.
    q=expit(logit(a)+offset)
    return q

def offsets_from_summary(s):
    a=s["transition_fit_roles"]
    def rate(r):
        if not 0<r["fog"]<r["n"]:raise ValueError("degenerate reference counts")
        return r["fog"]/r["n"]
    if sum(a[str(i)]["train"]["n"] for i in (0,1))!=s["train"]["n"] or sum(a[str(i)]["cal"]["n"] for i in (0,1))!=s["cal"]["n"]:raise ValueError("transition denominator mismatch")
    if sum(a[str(i)]["train"]["fog"] for i in (0,1))!=s["train"]["fog"] or sum(a[str(i)]["cal"]["fog"] for i in (0,1))!=s["cal"]["fog"]:raise ValueError("transition numerator mismatch")
    pairs={"baseline":(rate(s["cal"]),rate(s["train"])),"q01":(rate(a["0"]["cal"]),rate(a["0"]["train"])),"q11":(rate(a["1"]["cal"]),rate(a["1"]["train"]))}
    return {k:dict(calibration_prior=u,training_prior=v,offset=prior_offset(u,v),odds_multiplier=float(np.exp(prior_offset(u,v)))) for k,(u,v) in pairs.items()}
