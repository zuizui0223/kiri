import pandas as pd,numpy as np,torch,csv
from torch import nn
import torch.nn.functional as F
from scipy.stats import spearmanr
torch.set_num_threads(1)
df=pd.read_csv('external/mountain/data.csv.gz',dtype={'STATION':str})
assert df.STATION.nunique()==154 and df[df.mount].STATION.nunique()==54
def distance(a):
 lat,lon=np.deg2rad(a.lat.to_numpy()),np.deg2rad(a.lon.to_numpy())
 return 12742*np.arcsin(np.sqrt(np.sin((lat[:,None]-lat)/2)**2+np.cos(lat[:,None])*np.cos(lat)*np.sin((lon[:,None]-lon)/2)**2))
def geom(a):
 groups,g=np.unique(a.STATION,return_inverse=True)
 ss=a.drop_duplicates('STATION').set_index('STATION').loc[groups]
 reg=ss.region.values;z=ss.z.values
 H=(reg[:,None]==reg)
 P=H&(distance(ss)<=150)&(np.abs(z[:,None]-z)<=100)
 return g,ss,H,np.where(np.triu(P,1))
def feat(a):
 return torch.tensor(np.c_[a.night,a.sin,a.cos,a.z/1000,a.slope,a.rh,a.lcl.clip(0,3000),a.mci,a.nd2,a.speed,a.v3,a.relief,a.speed*a.v3],dtype=torch.float32)
def fit(a,h):
 g,ss,H,(l,r)=geom(a)
 X=feat(a);Z=feat(h);mu=X.mean(0);sd=X.std(0).clamp_min(1e-7)
 X=((X-mu)/sd).clip(-4,4);Z=((Z-mu)/sd).clip(-4,4)
 G=torch.tensor(H/H.sum(1,keepdims=True),dtype=torch.float32)
 k=torch.tensor(g);Y=torch.tensor(a.fog.values,dtype=torch.float32)
 n=torch.bincount(k)
 avg=lambda p:torch.zeros(len(ss)).scatter_add(0,k,p)/n
 freq=avg(Y)
 sign=torch.sign(freq[l]-freq[r])
 out={}
 for name in ['hour','residual','rank','joint']:
    for seed in [31,71,103]:
        torch.manual_seed(seed)
        net=nn.Sequential(nn.Linear(13,24),nn.SiLU(),nn.Linear(24,12),nn.SiLU(),nn.Linear(12,1))
        nn.init.constant_(net[-1].bias,-4)
        opt=torch.optim.AdamW(net.parameters(),lr=.012)
        for _ in range(85):
            q=net(X).flatten()
            loss=F.binary_cross_entropy_with_logits(q,Y)
            p=avg(q.sigmoid())
            if name in ['residual','joint']:
                e=p-freq
                loss=loss+.15*(e-G@e).abs().mean()
            if name in ['rank','joint'] and (sign!=0).any():
                log=(p+.0001).log()
                loss=loss+.0006*F.softplus(-sign*(log[l]-log[r]))[sign!=0].mean()
            opt.zero_grad();loss.backward();opt.step()
        out[name]=out.get(name,0)+net(Z).flatten().sigmoid().detach().numpy()/3
 return out
def evaluate(test,period,subset,rows):
 g,ss,H,(l,r)=geom(test)
 avg=lambda p:np.bincount(g,weights=p)/np.bincount(g)
 center=lambda p:p-H@p/H.sum(1)
 y=avg(test.fog);m=H.sum(1)>1
 for key in ['mci','hour','residual','rank','joint']:
    pred=avg(test[key])
    d=(pred[l]-pred[r])*np.sign(y[l]-y[r]);v=y[l]!=y[r]
    hit=((np.sign(d[v])+1)/2)
    rows.append([period,subset,key,len(ss),len(test),int(test.fog.sum()),len(l),int(v.sum()),hit.sum(),hit.mean() if len(hit) else np.nan,100*abs(pred-y).mean(),100*np.sqrt(np.mean(center(pred-y)[m]**2)),spearmanr(center(pred)[m],center(y)[m]).statistic])
if __name__=='__main__':
 rows=[]
 for year in [2024,2023]:
    tests=[]
    for region in sorted(df[df.mount].region.unique()):
        tr=df[(df.year!=year)&(df.region!=region)]
        test=df[(df.year==year)&(df.region==region)&df.mount].copy()
        assert not set(test.STATION)&set(tr.STATION)
        for key,p in fit(tr,test).items():test[key]=p
        tests.append(test)
    d=pd.concat(tests)
    for name,part in [('mount',d),('no_summit',d[d.STATION!='72613014755']),('high',d[d.z>=500])]:
        evaluate(part,year,name,rows)
        for reg in sorted(part.region.unique()):
            sub=part[part.region==reg]
            if sub.STATION.nunique()>1:evaluate(sub,year,name+'_'+reg,rows)
 pd.DataFrame(rows,columns='test subset model sites hours positives pairs unequal correct accuracy MAE_pp within_RMSE_pp within_rho'.split()).to_csv('expand_us.csv',index=False,float_format='%.7g')
