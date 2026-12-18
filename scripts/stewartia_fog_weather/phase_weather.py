from phase_fields import fields,np
from fusion_fetch import R,S,csv
from scipy.stats import spearmanr,rankdata
from pyproj import Transformer
import os
F={k:v[-57:] for k,v in fields().items()}
obs=np.loadtxt('phase_obs.csv',skiprows=1,delimiter=',').reshape(4,57,-1)
assert np.all(obs[:,:,0]==np.array(S,int))
j=list(csv.DictReader(open('phase_joint.csv')))
assert [a['station'] for a in j]==S
for k in j[0]:
 if k!='station':F['test_'+k]=np.array([float(r[k]) for r in j])
height=np.array([R[s][2] for s in S])
pr=Transformer.from_crs(4326,6933,always_xy=True)
blocks=np.floor(np.array([pr.transform(*R[s][:2]) for s in S])/150000)
def partial(x,y,z):
    a=rankdata(np.c_[x,y],axis=0)
    b=np.c_[np.ones(len(z)),rankdata(z,axis=0)]
    return np.corrcoef((a-b@np.linalg.lstsq(b,a,rcond=None)[0]).T)[0,1]
def rho(a,b):
    a=rankdata(a,axis=1);b=rankdata(b,axis=1)
    a-=a.mean(1,keepdims=True);b-=b.mean(1,keepdims=True)
    return (a*b).sum(1)/np.sqrt((a*a).sum(1)*(b*b).sum(1))
def compare(h):
    g=np.unique(blocks[h],axis=0,return_inverse=True)[1].ravel()
    J=g.max()+1;L={}
    for r in np.random.default_rng(267).integers(J,size=(1999,J)):
        a=np.repeat(np.arange(len(g)),np.bincount(r,minlength=J)[g])
        L.setdefault(len(a),[]).append(a)
    return [np.array(v) for v in L.values()]
with open('phase_skill.csv','w') as f:
 w=csv.writer(f);w.writerow('period target predictor n baseline_rho rho gain lo hi partial_height_wet'.split())
 for period,d in [('post',obs[:2]),('prior',obs[2:])]:
    n,x,u,m,y,v=d[:,:,2:].transpose(2,0,1)
    valid=(n+m>=6000)&(m>=200)&(n>=200)
    ok=valid.all(0)
    print(period,ok.sum(),d[:,ok,2:].sum((0,1)))
    for target,a in [('dry_fog',x/n),('wet_fog',y/m),('wet_other_low',(v-y)/m),('fog',(x+y)/(n+m))]:
        for group in [['dry_ground','wet_ground','dry_joint','wet_joint','test_dry_contact','test_wet_contact','test_elevated_flag','test_surface'],['dry_band','wet_band','dry_gradient','wet_gradient','band']]:
            h=ok&np.isfinite(F[group[0]])
            q=a[:,h].mean(0);b=F['surface'][h];s=spearmanr(q,b).statistic
            draws=compare(h) if period=='post' else []
            for k in group:
                t=F[k][h]
                r=spearmanr(t,q).statistic
                delta=[rho(t[i],q[i])-rho(b[i],q[i]) for i in draws]
                ci=np.nanpercentile(np.concatenate(delta),[2.5,97.5]) if draws else [np.nan]*2
                w.writerow([period,target,k,h.sum(),*np.round([s,r,r-s,*ci,partial(t,q,np.c_[height[h],F['wet_share'][h]])],5)])
