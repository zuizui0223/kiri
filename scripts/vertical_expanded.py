"""Prespecified orbit expansion and genuinely new orbit evaluation."""
import sys,glob
from pathlib import Path
import numpy as np,pandas as pd,h5py
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from vertical_pairs import labels,collocate
NEW=[4,12,19,28,35,42,54,61,68,77,84,91]
C=['low_lwc','low_rh','low_omega']
def orbit(index):
    p=glob.glob('orbit/*.h5');assert len(p)==1
    out=Path('pairs');out.mkdir(exist_ok=True)
    required=['Obs/elevation','Obs/height','Obs/Latitude','Obs/Longitude','Obs/time','Obs/CLOUDSAT_CALIOP_Colocation_Distance','Retrieved/convergence_status','Retrieved/liquid_water_content','Retrieved/ice_water_content','Retrieved/rain_water_content']
    with h5py.File(p[0]) as f:missing=[k for k in required if k not in f]
    if missing:
        (out/f'excluded_{index}.txt').write_text(str(missing));return
    s=labels(p[0])
    s=s[~(s.lat.between(23,47)&s.lon.between(122,149))].copy()
    if s.empty:
        (out/f'excluded_{index}.txt').write_text('no eligible profiles');return
    s['orbit']=Path(p[0]).name.split('_')[1]
    x=pd.concat([collocate(t) for _,t in s.groupby(s.utc.dt.floor('h'))])
    x['index']=index
    x.to_csv(out/f'ccm_{index}.csv.gz',index=False)
def score():
    old=sorted(Path('old').rglob('ccm_*.csv.gz'));new=sorted(Path('new').rglob('ccm_*.csv.gz'))
    excludes=list(Path('new').rglob('excluded_*.txt'))
    assert len(old)==4 and len(new)+len(excludes)==len(NEW),(len(old),len(new),len(excludes))
    d=pd.concat([pd.read_csv(p).assign(new=p in new) for p in old+new],ignore_index=True)
    d['orbit']=d.orbit.astype(str)
    assert not set(d[d.new].orbit)&set(d[~d.new].orbit)
    d[C]=d[C].replace([np.inf,-np.inf],np.nan)
    d['latcell']=(d.lat*4).round();d['loncell']=(d.lon*4).round()
    d['wt']=1/d.groupby(['orbit','hour','latcell','loncell']).station.transform('size')
    scores=[]
    for orbit,t in d[d.new].groupby('orbit'):
        for fit_scope,tr in [('historical_4',d[~d.new]),('expanded_leave_orbit',d[d.orbit!=orbit])]:
            for domain,u in [('all',tr),('land',tr[tr.land]),('mountain',tr[tr.land&(tr.elev>=200)])]:
                if len(u)<100 or u.low.nunique()<2:continue
                mod=HistGradientBoostingClassifier(max_iter=65,max_leaf_nodes=7,max_depth=3,learning_rate=.06,l2_regularization=5,min_samples_leaf=80,early_stopping=False,random_state=1227).fit(u[C],u.low.astype(int),sample_weight=u.wt/u.wt.mean())
                prev=np.average(u.low,weights=u.wt)
                for target,v in [('all',t),('land',t[t.land]),('mountain',t[t.land&(t.elev>=200)])]:
                    if v.empty:continue
                    p=mod.predict_proba(v[C])[:,1];y=v.low.astype(int)
                    scores.append(dict(orbit=orbit,fit=fit_scope,train=domain,test=target,n=len(v),positive=y.sum(),cells=v.wt.sum(),brier=np.average((y-p)**2,weights=v.wt),ref_brier=np.average((y-prev)**2,weights=v.wt),auc=roc_auc_score(y,p,sample_weight=v.wt) if y.nunique()>1 else np.nan))
    out=Path('results');out.mkdir(exist_ok=True)
    q=pd.DataFrame(scores);q.to_csv(out/'orbit_metrics.csv',index=False)
    d.groupby(['new','orbit']).agg(n=('low','size'),land=('land','sum'),positive=('low','sum')).to_csv(out/'coverage.csv')
    q.groupby(['fit','train','test'])[['brier','ref_brier','auc']].mean().to_csv(out/'macro.csv')
    print('COVERAGE',len(d),d.orbit.nunique(),'excluded',len(excludes),flush=True)
    print(q.groupby(['fit','train','test'])[['brier','ref_brier','auc']].mean().to_string(),flush=True)
if __name__=='__main__':
    if sys.argv[1]=='score':score()
    else:orbit(int(sys.argv[1]))
