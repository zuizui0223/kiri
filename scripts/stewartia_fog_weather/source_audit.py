from international import *
from foreign_obs import ids
from reports import read
from collections import Counter
src=load('foreign')
def describe(label,group,arr,w):
    z=np.stack([a[:,:3].sum(0) for a in arr])
    n,k,l=z.sum(0)
    w.writerow([label,group,len(z),n,k,l,k/n,l/n,k/l if l else '',np.median(z[:,1]/z[:,0])])
with open('source_rates.csv','w') as f:
 w=csv.writer(f);w.writerow('source group sites n fog low fog_rate low_rate fog_among_low site_median'.split())
 for c in sorted(set(candidates[s]['CTRY'] for s in src)):
    describe('foreign',c,[a for s,a in src.items() if candidates[s]['CTRY']==c],w)
 describe('foreign','all',src.values(),w)
 J=load('y2016')
 describe('Japan','high',[J[s] for s in target],w)
 describe('Japan','all',[J[s] for s in S],w)
# Low visibility irrespective of weather code. No target labels used in fitting.
low={s:v[:,[0,2]] for s,v in src.items()}
el,nl=rates(low,target)
e,n=rates(src,target)
with open('visibility_test.csv','w') as f:
 w=csv.writer(f);w.writerow('year endpoint model obs pred mae_pp rho'.split())
 for y in [2018,2020,2021,2022]:
    B=load('y'+str(y))
    for idx,name,mat in [(1,'fog_ET',e),(1,'fog_MLP',n),(2,'low_ET',el),(2,'low_MLP',nl)]:
        obs=np.array([B[s][:,idx].sum()/B[s][:,0].sum() for s in target])
        p=np.array([np.average(a,weights=B[s][:,0]) for s,a in zip(target,mat)])
        w.writerow([y,idx,name,obs.mean(),p.mean(),100*abs(p-obs).mean(),spearmanr(obs,p).statistic])
print('missing',[(s,candidates[s]['CTRY']) for s in ids if not __import__('pathlib').Path(s+'_2016.csv').exists()])
