"""Explicit alternatives to the historical ISD MW/AW + VIS target.
No inference of liquid phase or present weather from absence of a weather code.
Official ISD format and WMO 4677/4680 tables distinguish current, recent and
patchy fog. Only retained QC-passing decoded MW/AW codes are available here.
"""
import numpy as np
HIST_MW=set(range(42,50));HIST_AW={30,32,33,34,35}
AMB_MW={11,12,28,40,41};AMB_AW={20,31}
PATCH_MW={11,12,41};PATCH_AW={31}
RECENT_MW={28};RECENT_AW={20}
DISTANT_MW={40}
def codes(s):
    if s is None or (isinstance(s,float) and np.isnan(s)):return set()
    return {int(v) for v in str(s).split(";") if v.isdigit()}
def labels(vis,mw,aw):
    if not np.isfinite(vis):return dict.fromkeys(("historical","explicit_negative","patch_inclusive","current_code_only","strong_contrast"),np.nan)
    m,a=codes(mw),codes(aw)
    pos=bool(m&HIST_MW or a&HIST_AW);amb=bool(m&AMB_MW or a&AMB_AW)
    old=1. if pos and not amb and vis<1000 else 0. if not pos and not amb and vis>=1000 else np.nan
    explicit=old if old==1 or (old==0 and (m or a)) else np.nan
    patch=bool(m&(HIST_MW|PATCH_MW) or a&(HIST_AW|PATCH_AW))
    past_or_distant=bool(m&(RECENT_MW|DISTANT_MW) or a&RECENT_AW)
    # Sensitivity: include partial/shallow/patchy codes only where VIS <1km.
    # Distinguish recent/distant from current local codes; no assumption of
    # absence for recent/distant when there is no other usable evidence.
    inclusive=1. if patch and vis<1000 else 0. if not patch and not past_or_distant and vis>=1000 else np.nan
    # Separate observed present-weather-coded fog target, independent of 1km
    # threshold. It is a different estimand, not a better VIS-defined label.
    current=1. if patch else 0. if (m or a) and not past_or_distant and vis>=1000 else np.nan
    strong=old if old==1 or (old==0 and vis>=5000) else np.nan
    return dict(historical=old,explicit_negative=explicit,patch_inclusive=inclusive,current_code_only=current,strong_contrast=strong)
