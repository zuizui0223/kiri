import pandas as pd,numpy as np
from scipy.stats import spearmanr,rankdata
import itertools
a=pd.read_csv('crest_sites.csv',dtype={'id':str}).query("valid and type=='summit'")
f=pd.read_csv('wind_inputs.csv',dtype={'id':str}).query('km==50')
a=a.merge(f,on='id')
a['tpi1']=a.z-a.avg1
t=['z','tpi','tpi1','relief']
m=['dirE','dirN','exposure','flux','lift','inversion','gap_km','near']
def cv(b,cols):
 x=b[cols].values;y=b.observed.values
 def pred(ix):
    mask=np.ones(len(b),bool);mask[ix]=False
    u=x[mask];mu=u.mean(0);sd=u.std(0).clip(1e-9)
    z=(u-mu)/sd
    coef=np.linalg.solve(z.T@z+10*np.eye(z.shape[1]),z.T@(y[mask]-y[mask].mean()))
    return (y[mask].mean()+(x[ix]-mu)/sd@coef).clip(0,1)
 p=np.array([pred([i])[0] for i in range(len(y))])
 scores=[]
 for i,j in itertools.combinations(range(len(y)),2):
    u,v=pred([i,j])
    scores.append(.5+.5*np.sign((u-v)*(y[i]-y[j])))
 return np.array([np.mean(abs(p-y))*100,np.std(p-y)*100,spearmanr(p,y)[0],np.mean(scores)])
out=[]
for name,b in [('all',a)]+[(k,a[a.id!=k]) for k in a.id]:
 out.append([name,*(cv(b,t+m)-cv(b,t))])
pd.DataFrame(out,columns=['removed','dMAE','dCenteredRMSE','dRho','dPairAccuracy']).to_csv('wind_stability.csv',index=False,float_format='%.7f')
rng=np.random.default_rng(518)
d=pd.read_csv('wind_predictions.csv',dtype={'id':str})
stats=[]
for target in ['observed','future','dry']:
 b=d[d[target].notna()].pivot(index='id',columns='model',values='predicted')
 y=d.drop_duplicates('id').set_index('id').loc[b.index,target].values
 ix=rng.integers(len(y),size=(10000,len(y)))
 def score(k):
    q=b[k].values[ix];e=(q-y[ix])*100
    def ranks(v):
        v=rankdata(v,axis=1);v-=v.mean(1,keepdims=True)
        with np.errstate(invalid='ignore'):return v/np.linalg.norm(v,axis=1,keepdims=True)
    return np.array([abs(e).mean(1),e.std(1),(ranks(q)*ranks(y[ix])).sum(1)])
 for k,c in [('full','terrain'),('full','noInversion'),('full','noSupply'),('full','noWind'),('geoFull','geo')]:
    for metric,v in zip(['MAE','centeredRMSE','rho'],score(k)-score(c)):
        stats.append([target,k,c,metric,*np.nanquantile(v,[.025,.975])])
pd.DataFrame(stats,columns='target model ref metric low high'.split()).to_csv('wind_intervals.csv',index=False,float_format='%.6f')
