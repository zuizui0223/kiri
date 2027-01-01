"""RF57 exploratory relative-support cap after RF56 failure; not fresh validation.
No refit and no selection based on external target labels. Fixed symmetric cap
of 50% of distance to probability boundary, on top of existing RF54 offset.
"""
from pathlib import Path
import calendar,json
import numpy as np,pandas as pd
O=Path('rf57');O.mkdir(exist_ok=True)
def limited(p,d):
    p=np.asarray(p,float);d=np.asarray(d,float)
    lim=.5*np.minimum(p,1-p)
    return p+np.clip(d,-lim,lim)
B=pd.read_csv('rf54/predictions.csv.gz')
B=B[B.panel.isin(['known_40km_min3','known_40km_min3_year'])&B.arm.eq('direction_nested')].copy()
B['relative']=limited(B.v12,B.pred-B.v12)
assert np.all(B.relative.between(0,1))
assert (B.relative[B.v12.gt(0)]>0).all()
assert (B.relative[B.v12.lt(1)]<1).all()
A=[]
for arm,col in [('v12','v12'),('rf54','pred'),('relative_cap','relative')]:
    q=B.assign(arm=arm,ae=abs(B[col]-B.y),se=(B[col]-B.y)**2,bias=B[col]-B.y)
    A.append(q)
R=pd.concat(A,ignore_index=True)
R.to_csv(O/'camera_predictions.csv.gz',index=False,compression='gzip')
# For the joint region-year panel, equal weight across years within a region,
# identical to RF54 aggregation.
S=R.groupby(['panel','arm','region','year'],dropna=False).agg(mae=('ae','mean'),mse=('se','mean'),groups=('y','size')).reset_index()
S=S.groupby(['panel','arm','region']).agg(mae=('mae','mean'),mse=('mse','mean'),groups=('groups','sum')).reset_index()
S.to_csv(O/'camera_region_scores.csv',index=False)
M=S.groupby(['panel','arm']).agg(mae=('mae','mean'),mse=('mse','mean'),regions=('region','nunique'),groups=('groups','sum')).reset_index()
M.to_csv(O/'camera_macro_scores.csv',index=False)
# Freeze adjusted monthly baselines independently before accessing observations.
C=pd.read_csv('rf56/frozen_offsets.csv')
P=[]
for r in C.itertuples():
    for m in range(1,13):
        p=getattr(r,'m'+str(m));d=r.direction_nested_delta
        P.append(dict(site=r.site,month=m,v12=p,rf54=np.clip(p+d,0,1),relative_cap=limited(p,d)))
P=pd.DataFrame(P);P.to_csv(O/'external_frozen_months.csv',index=False)
Y=pd.read_csv('rf55/observations.csv').merge(C[['site','name','supported','raster_valid','height_ok']],on='site',validate='m:1')
Y=Y[Y.raster_valid&Y.height_ok].copy()
A=[]
for r in Y.itertuples():
    ms=list(range(3*int(r.quarter)-2,3*int(r.quarter)+1)) if pd.isna(r.month) else [int(r.month)]
    q=P[P.site.eq(r.site)&P.month.isin(ms)].sort_values('month')
    w=[calendar.monthrange(int(r.year),m)[1] for m in ms]
    assert q.month.tolist()==ms
    for a in ['v12','rf54','relative_cap']:
        pred=float(np.average(q[a],weights=w))
        A.append(dict(site=r.site,name=r.name,source=r.source,endpoint=r.endpoint,year=r.year,month=r.month,quarter=r.quarter,supported=r.supported,arm=a,pred=pred,observed=r.observed,ae=abs(pred-r.observed),se=(pred-r.observed)**2,bias=pred-r.observed))
T=pd.DataFrame(A);T.to_csv(O/'external_predictions.csv',index=False)
U=T.groupby(['source','endpoint','site','name','supported','arm']).agg(mae=('ae','mean'),mse=('se','mean'),bias=('bias','mean'),groups=('ae','size')).reset_index()
U.to_csv(O/'external_site_scores.csv',index=False)
X=[]
for panel,q in [('all',U),('supported',U[U.supported])]:
    z=q.groupby(['source','endpoint','arm']).agg(mae=('mae','mean'),mse=('mse','mean'),bias=('bias','mean'),sites=('site','size')).reset_index()
    z['panel']=panel;X.append(z)
Z=pd.concat(X,ignore_index=True)
Z.to_csv(O/'external_macro_scores.csv',index=False)
J=dict(product_modified=False,rule='cap RF54 delta to +/-0.5*min(p,1-p); strength unchanged',camera=M.to_dict('records'),external=Z.to_dict('records'),limitations='Exploratory modification motivated by RF56 external failure; both panels are reused and neither is prospective validation. No model or cap strength fitted to the external labels. NOAA low visibility is not necessarily fog; historical/partial year compared to public normals. Camera baseline is period-matched camera prediction, not the published monthly raster.')
(O/'decision.json').write_text(json.dumps(J,indent=2));print(json.dumps(J,indent=2))
