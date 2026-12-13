"""Report-system sensitivity of frozen synchronous observed fog contrasts.

Low visibility is not independent fog truth. Its partition is a diagnostic
of label ascertainment on all matched valid visibility reports.
"""
import numpy as np
from kiri.synchronous_fog_contrasts import matched_bins,standardized,DAYS,HOURS,MAX_LAG_MIN

MODES=("fog_original","fog_same_report_type","fog_both_codes","fog_same_type_both_codes",
       "low_visibility_all","confirmed_fog_all_visibility","unclassified_low_visibility",
       "unknown_label_all_visibility","code_available_all_visibility","code_available_clear_visibility",
       "aviation_report_all_visibility","contrast_lower_valid_visibility","contrast_upper_valid_visibility")

def measure(a,b,mask,min_days):
    for q in (a,b):
        if any(np.asarray(q[k]).shape!=(HOURS,) for k in ("fog","time","visibility","code","type")):
            raise ValueError("hour lattice")
        y=q["fog"];v=q["visibility"];c=q["code"];r=q["type"]
        known=np.isfinite(y);vis=np.isfinite(v)
        if not np.isin(y[known],[0,1]).all() or np.any(known&~vis) or np.any((y==1)&(v>=1000)) or np.any((y==0)&(v<1000)):
            raise ValueError("label definition")
        if not np.isin(c[np.isfinite(c)],[0,1]).all() or not np.isin(r[np.isfinite(r)],[12,15]).all():
            raise ValueError("report metadata")
        if np.any(vis&(~np.isfinite(c)|~np.isfinite(r))):raise ValueError("missing report metadata")
    ya,yb=a["fog"],b["fog"];ta,tb=a["time"],b["time"]
    va,vb=a["visibility"],b["visibility"]
    ca,cb=a["code"],b["code"];ra,rb=a["type"],b["type"]
    allvis=np.isfinite(va)&np.isfinite(vb)
    same=np.isfinite(ra)&(ra==rb)
    both=(ca==1)&(cb==1)
    clear=allvis&(va>=1000)&(vb>=1000)
    def score(x,y,m):
        x,n=matched_bins(np.where(m,x,np.nan),ta,np.where(m,y,np.nan),tb)
        return standardized(x,n,mask,min_days)
    all_slots=np.ones(HOURS,bool)
    # Same support and weights for the low-visibility partition.
    lowa,lowb=va<1000,vb<1000
    fa,fb=ya==1,yb==1
    ua,ub=lowa&~fa,lowb&~fb
    z={
      "fog_original":score(ya,yb,all_slots),
      "fog_same_report_type":score(ya,yb,same),
      "fog_both_codes":score(ya,yb,both),
      "fog_same_type_both_codes":score(ya,yb,same&both),
      "low_visibility_all":score(lowa,lowb,allvis),
      "confirmed_fog_all_visibility":score(fa,fb,allvis),
      "unclassified_low_visibility":score(ua,ub,allvis),
      "unknown_label_all_visibility":score(~np.isfinite(ya),~np.isfinite(yb),allvis),
      "code_available_all_visibility":score(ca,cb,allvis),
      "code_available_clear_visibility":score(ca,cb,clear),
      "aviation_report_all_visibility":score(ra==15,rb==15,allvis),
      # Bounds for A-B: known FG is fixed positive; unknown low visibility
      # can be either FG or not; high visibility cannot be FG by definition.
      # These are conditional report-classification bounds, NOT bounds
      # for atmospheric liquid water or all hours including missing VIS.
      "contrast_lower_valid_visibility":score(fa,lowb,allvis),
      "contrast_upper_valid_visibility":score(lowa,fb,allvis)}
    v=[z[k] for k in ("low_visibility_all","confirmed_fog_all_visibility","unclassified_low_visibility","contrast_lower_valid_visibility","contrast_upper_valid_visibility")]
    if len({(r["gate"],r["known_slots"],r["day_bins"],r["min_days"]) for r in v})!=1:
        raise ValueError("partition support")
    if v[0]["gate"] and not np.isclose(v[0]["delta"],v[1]["delta"]+v[2]["delta"],rtol=0,atol=1e-12):
        raise ValueError("partition identity")
    if v[0]["gate"]:
        lo,hi=v[3]["delta"],v[4]["delta"]
        if not -1-1e-12<=lo<=v[1]["delta"]+1e-12 or not v[1]["delta"]-1e-12<=hi<=1+1e-12:
            raise ValueError("classification bound identity")
        if not lo-1e-12<=v[0]["delta"]<=hi+1e-12:
            raise ValueError("low visibility contrast outside classification bounds")
    # Comparator on exactly the restricted samples, with identical weights;
    # no attempt to attribute change to coding vs selective conditioning.
    return z
