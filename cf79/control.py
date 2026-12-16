import numpy as np,pandas as pd,sys
from pathlib import Path
from kiri import mci
p=Path(__file__).resolve().parent
d=pd.read_csv(p/'sites.csv')
r=pd.read_csv(sys.argv[1])
assert np.array_equal(r.id,d.id)
d[['H50','Hpeak']]=r[['H50','Hpeak']]
if not (p/'lowest.csv').exists():
    ids,w=mci.bilinear_corners(d.lon,d.lat)
    a=np.array([np.load(f)[10] for f in sorted(Path('raw').glob('*_7_0.npy'))])/9.80665
    assert a.shape==(48,4,79)
    pd.DataFrame({'id':d.id,'lowest':(a.mean(0)*w).sum(0)}).to_csv(p/'lowest.csv',index=False)
d=d.merge(pd.read_csv(p/'lowest.csv'),on='id',validate='one_to_one')
rows=[]
for label,s in [('all',d),('fixed36',d[d.fixed36==1]),('other43',d[d.fixed36==0])]:
 y=s.CFmin.to_numpy()
 base=np.column_stack([np.ones(len(s)),s.max_km,s.RH150,pd.get_dummies(s.region,drop_first=True,dtype=float)])
 for km in (50,100,200):
  g=s[f'group{km}'].values
  for floor in (False,True):
   X0=np.c_[base,s.lowest] if floor else base
   for name in ['none','H50','Hpeak']:
    X=X0 if name=='none' else np.c_[X0,s[name]]
    pred=np.zeros(len(s))
    for group in np.unique(g):
     test=g==group
     pred[test]=X[test]@np.linalg.lstsq(X[~test],y[~test],rcond=None)[0]
    err=abs(pred-y)
    if name=='none':ref=err
    diff=pd.Series(ref-err).groupby(g).mean()
    rows.append([label,km,floor,name,err.mean(),(ref-err).mean(),diff.mean(),(diff>0).sum(),len(diff),s.lowest.rank().corr(s[name].rank()) if name!='none' else np.nan])
out=pd.DataFrame(rows,columns='subset km terrain_control added MAE gain group_gain wins groups rho_lowest'.split())
print(out.query('km==100').round(3).to_string(index=False))
out.to_csv(sys.argv[2],index=False)
