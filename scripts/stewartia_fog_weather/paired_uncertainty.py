import pandas as pd,numpy as np
rng=np.random.default_rng(135)
rows=[]
for yr,d in pd.read_csv('paired_days.csv').groupby('year'):
 a=d.pivot_table(index='date',columns='model',values='sum',aggfunc='sum')
 n=d[d.model=='raw'].groupby('date')['size'].sum().loc[a.index].to_numpy()
 ix=rng.integers(0,len(n),(10000,len(n)))
 for model,base in [('sat_moe','moe'),('sat_moe','sat_equal'),('sat_moe','sat_linear'),('sat_moe','raw'),('rank','split'),('split','raw'),('rank','raw'),('sat_split','split'),('sat_rank','rank'),('sat_rank','sat_split'),('sat_linear','linear'),('sat_flat','flat')]:
    if model not in a:continue
    v=(a[model]-a[base]).to_numpy()
    q=np.quantile(100*v[ix].sum(1)/n[ix].sum(1),[.025,.975])
    rows.append([yr,model,base,len(n),n.sum(),100*v.sum()/n.sum(),*q])
pd.DataFrame(rows,columns='year model ref dates n delta_pp low high'.split()).to_csv('paired_uncertainty.csv',index=False,float_format='%.4f')
