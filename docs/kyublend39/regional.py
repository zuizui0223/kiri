"""Score the Kyushu subset excluding Shimonoseki from the evaluation rectangle."""
import pandas as pd
from pathlib import Path
p=Path('blend39')
d=pd.read_csv(p/'stations.csv')
pairs=pd.read_csv(p/'pairs.csv')
ky=d.ky & (d.name!='SHIMONOSEKI')
rows=[]
for region,sel in [('Kyushu',ky),('Kyushu_reserved',ky&d.hold),('Reserved',d.hold),('CV',~d.hold),('Japan',d.e.notna())]:
    for band,mask in [('all',d.e.notna()),('<400',d.e<400),('<600',d.e<600),('400-600',(d.e>=400)&(d.e<600)),('600-800',(d.e>=600)&(d.e<800)),('400-800',(d.e>400)&(d.e<800))]:
        q=d[sel&mask]
        a=pairs[pairs.i.isin(q.s)&pairs.j.isin(q.s)]
        for m in ['step','blend','low','high']:
            rows.append([region,band,m,len(q),q.b.nunique(),100*(q[m]-q.fog).abs().mean(),len(a),100*a[m].mean(),(a.dz<=10).sum(),100*a.loc[a.dz<=10,m].mean()])
r=pd.DataFrame(rows,columns='region band model n blocks mae_pp pairs rank_pct strict_n strict_pct'.split())
r.to_csv('regional.csv',index=False,float_format='%.6f')
u=d[(d.e>400)&(d.e<800)][['name','e','b','hold','fog','step','blend','low','high']].copy()
u.to_csv('transition.csv',index=False)
print(u.to_string(index=False))
print(r[(r.region.isin(['Kyushu','Reserved','Japan']))&(r.model.isin(['step','blend']))&r.band.isin(['all','<600','400-800'])].round(4).to_string(index=False))
