from transfer_robust import *
from scipy.stats import rankdata
p=rates(src,S,net=False)
b=[load('y'+str(y)) for y in years]
values=np.array([avg(v) for v in p])
obs=np.array([np.mean([d[s][:,1].sum()/d[s][:,0].sum() for d in b if s in d]) for s in S])
with open('transfer_index.csv','w') as f:
 w=csv.writer(f);w.writerow('id site altitude network_percentile raw_model observed_reference n_years'.split())
 for s,rank,raw,o in zip(S,rankdata(values),values,obs):
    w.writerow([s,R[s][-1],R[s][2],100*(rank-.5)/len(S),raw,o,sum(s in d for d in b)])
for group in [S,target,[s for s in S if s not in target]]:
 i=[S.index(s) for s in group]
 print(len(i),spearmanr(values[i],obs[i]).statistic,values[i].mean(),obs[i].mean())
for s in target:
 print(R[s][-1],round(values[S.index(s)]*100,3),round(obs[S.index(s)]*100,3))
