from profile_score import *
from scipy.stats import rankdata
def rho(a,b):
    a=rankdata(a,axis=1);b=rankdata(b,axis=1)
    a-=a.mean(1,keepdims=True);b-=b.mean(1,keepdims=True)
    return (a*b).sum(1)/np.sqrt((a*a).sum(1)*(b*b).sum(1))
G=np.unique(groups,axis=0,return_inverse=True)[1].ravel()
J=G.max()+1
idx=np.concatenate([np.where(G==j)[0] for j in range(J)])
draws=np.random.default_rng(411).integers(J,size=(4999,J))
by={}
for draw in draws:
    u=np.repeat(np.arange(len(S)),np.bincount(draw,minlength=J)[G])
    by.setdefault(len(u),[]).append(u)
with open('profile_rank.csv','w') as f:
 w=csv.writer(f);w.writerow('candidate baseline delta_rho lo hi'.split())
 for i,j in [(2,0),(3,1),(4,0),(5,1),(6,0),(7,1),(4,2),(5,3),(4,6),(5,7),(5,4)]:
    d=[]
    for a in by.values():
        u=np.asarray(a)
        d.extend(rho(o[u],q[u,i])-rho(o[u],q[u,j]))
    w.writerow([names[i],names[j],spearmanr(o,q[:,i]).statistic-spearmanr(o,q[:,j]).statistic,*np.percentile(d,[2.5,97.5])])
