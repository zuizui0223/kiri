"""Post-hoc checks; run on the unzipped lifetime artifact in out/."""
import pandas as pd
from sklearn.metrics import average_precision_score
x=pd.read_csv('out/spaceyear.csv')
rows=[]
for panel,g in [('peaks',x[x.station.isin(['Aso','Unzen'])]),('five',x)]:
 g=g[g.groupby('utc').station.transform('size')==g.station.nunique()]
 for k in ['adaptive','raw','single','matched','two','vis']:
    for st,v in g.groupby('station'):
        hit=v[k+'_hit'].eq(1)
        rows.append([panel,k,st,len(v),int(v.fog.sum()),int(hit.sum()),int(v.fog[hit].sum()),v.below.mean()])
    h=g.dropna(subset=['prior'])
    print(panel,k,'AP complete',average_precision_score(h.fog,h[k]))
    print('rank of binary rates',g.groupby('station')[['fog',k+'_hit']].mean().corr(method='spearman').iloc[0,1])
 print(g[g.fog.eq(1)&g.prior.isna()].prior_vis.value_counts(dropna=False))
pd.DataFrame(rows,columns="panel model site n fog flags tp below".split()).to_csv('out/flag_check.csv',index=False)
