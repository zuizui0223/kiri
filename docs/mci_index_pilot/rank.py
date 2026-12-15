"""Run with python rank.py panel/panel.csv.gz from corrected archive."""
import sys, hashlib
from pathlib import Path
import pandas as pd
from scipy.stats import spearmanr
p=Path(sys.argv[1])
assert hashlib.sha256(p.read_bytes()).hexdigest()=='b398e6789cc09a76288a8bebdb8115098999b0c1b9a6e1fc85f7f17fbe5aa263'
d=pd.read_csv(p,low_memory=False,dtype={'station_id':str})
assert not d.duplicated(['station_id','slot']).any()
d['lowvis']=(d.visibility_m<1000).astype(float).where(d.visibility_m.notna())
d['year']=d.slot.str[:4].astype(int)
def rank(t,col):
    if len(t)<3 or min(t[col].nunique(),t.obs.nunique())<2: return float('nan')
    return spearmanr(t[col],t.obs).statistic
for mode,keep in [('strict',d.thermodynamic_supported & d.thermodynamic_below_ground_weight.eq(0)),('surface',d.profile_supported & ~d.below_model_surface)]:
    data=d[keep & d.raw_cf.notna()]
    for period,a in [('all',data),('2005+2018',data[data.year.isin([2005,2018])])]:
        for outcome in ['y','lowvis']:
            b=a.dropna(subset=[outcome])
            t=b.groupby('station_id').agg(region=('region','first'),name=('station_name','first'),n=(outcome,'size'),obs=(outcome,'mean'),paired=('raw_cf','mean'),lowest=('lowest_level_cf','mean'))
            t['all_slots']=a.groupby('station_id').raw_cf.mean()
            t['months']=b.groupby('station_id').month.nunique()
            if mode=='strict' and period=='all': print(t.round(4).to_string())
            for minimum in [1,50,100]:
                u=t[t.n>=minimum]
                leave=[rank(u[u.region!=r],'paired') for r in u.region.unique()]
                print(mode,period,outcome,minimum,len(u),u.region.nunique(),*[round(rank(u,c),3) for c in ('paired','all_slots','lowest')],round(min(leave),3),round(max(leave),3))
