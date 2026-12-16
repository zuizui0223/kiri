import numpy as np,pandas as pd
e=pd.read_csv('events.csv.gz')
rows=[]
for cut in [0,.01,.05]:
 for limit in [0.1,0.05,0.025]:
  q=e[(e.cut==cut)&(e.n>=1)&(abs(e.prior_diff)<=limit)&(abs(e.trend_diff)<=limit*1.5)].copy()
  z=q[q.kind=='onset']
  t=z.groupby('day').relief.agg(['sum','size']).values
  b=t[np.random.default_rng(2026).integers(len(t),size=(5000,len(t)))].sum(axis=1)
  q['bin']=np.floor(q.prior/.1)
  q['h']=(q.hour-10)//2
  pair=q.groupby(['h','bin','kind']).relief.agg(['size','mean']).unstack().dropna()
  w=pair['size']['onset']
  rows.append([cut,limit,len(z),z.cell.nunique(),z.observed.mean(),z.estimated.mean(),z.relief.mean(),*np.percentile(b[:,0]/b[:,1],[2.5,97.5]),z.prior_diff.mean(),z.trend_diff.mean(),w.sum(),np.average(pair['mean']['onset'],weights=w),np.average(pair['mean']['placebo'],weights=w)])
s=pd.DataFrame(rows,columns='cut caliper n cells observed estimated relief lower upper pre_gap trend_gap shared onset_matched placebo_matched'.split())
print(s.round(4).to_string(index=False));s.to_csv('balance.csv',index=False)
