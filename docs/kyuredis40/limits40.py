import pandas as pd
from pathlib import Path
o=Path('redis40')
s=pd.read_csv(o/'stations.csv')
target=s.groupby('b').low.transform('sum')
s['ceiling']=target.clip(upper=1)
ky=s[s.ky&(s.name!='SHIMONOSEKI')]
q=ky.groupby('b').agg(n=('s','size'),total=('low','sum'),observed=('fog','sum'))
# If a region includes a non-Kyushu station, the outside station can absorb excess.
q['all_n']=s.groupby('b').size()
q['total']=s.groupby('b').low.sum()
q['min_error']=(q.observed-q.total).clip(lower=0)+(q.total-q.observed-(q.all_n-q.n)).clip(lower=0)
print('Kyushu MAE floor pp',100*q.min_error.sum()/len(ky))
print(ky[ky.e>=600][['name','ceiling','fog','blend']])
print('baseline',100*abs(ky.fog-ky.blend).mean())
q.to_csv(o/'limits.csv')
