import numpy as np,pandas as pd
s=pd.read_csv('out56/samples.csv')
p=pd.read_csv('out56/pairs.csv')
t=s.pivot(index='date',columns='site',values='cloud')
rng=np.random.default_rng(56)
for m,a in t.groupby(t.index.str[:7]):
    v=a.to_numpy()
    u=v[rng.integers(len(v),size=(5000,len(v)))].mean(1)
    if m==t.index[0][:7]: boot=u
    else:boot+=u
for i,r in p.iterrows():
    z=(boot[:,t.columns.get_loc(r.a)]-boot[:,t.columns.get_loc(r.b)])/18
    p.loc[i,['lo','hi']]=np.quantile(z,[.025,.975])
    p.loc[i,'all_years']=all(r[y]*r.cloud>0 for y in ['2023','2024','2025'])
    p.loc[i,'linear1108']=(52*r.fog09+128*r.fog12)/180
p.to_csv('out56/stability.csv',index=False)
print(p.round(2).to_string(index=False))
