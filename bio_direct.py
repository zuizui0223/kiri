"""Run inside the downloaded bio artifact directory."""
import pandas as pd,numpy as np
rng=np.random.default_rng(30)
rows=[]
for (taxon,test),d in pd.read_csv('blocks.csv').groupby(['taxon','test']):
    a=d.groupby('area')[['raw','corrected']].mean()
    diff=a.corrected-a.raw
    if len(a)<4:continue
    low,high=np.quantile(rng.choice(diff.values,(10000,len(a))).mean(axis=1),[.025,.975])
    rows.append([taxon,test,len(a),len(d),diff.mean(),low,high,(diff>0).sum(),np.average(d.corrected-d.raw,weights=d.presence*(d.n-d.presence))])
pd.DataFrame(rows,columns='taxon test areas blocks delta low high wins pair_weighted'.split()).to_csv('direct.csv',index=False)
