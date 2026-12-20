"""Sensitivity to dropping each external calibration station; no Kyushu labels in fits."""
import numpy as np,pandas as pd
from scipy.optimize import minimize,brentq
from scipy.special import logit,expit
from sklearn.metrics import average_precision_score as ap
s=pd.read_csv("freqout/calibration.csv")
train=s.n.notna()
def fit(features,mask=train,penalty=10.):
    n=s.n[mask].to_numpy()
    y=s.fog[mask].to_numpy()
    X=s[features].to_numpy()
    X=((X-X[mask].mean(axis=0))/np.maximum(X[mask].std(axis=0),1)).clip(-3,3)
    X=np.column_stack([np.ones(len(s)),X])
    offset=logit(s.sat.values)
    def fun(b):
        v=(offset+X@b)[mask]
        return (n*np.logaddexp(0,v)-y*v).sum()+penalty/2*(b[1:]**2).sum(),X[mask].T@(n*expit(v)-y)+penalty*np.r_[0,b[1:]]
    ans=minimize(fun,np.zeros(X.shape[1]),jac=True,method="BFGS")
    assert np.linalg.norm(ans.jac)<.001
    print(features,penalty,ans.x)
    return expit(offset+X@ans.x)
features=["tpi1","tpi5","rough"]

a=pd.read_csv("tres/out/all.csv")[["station","utc","lee"]]
b=pd.read_csv("tres/out/spaceyear.csv")[["station","utc","fog"]]
rows=[]
for i in [-1,*s.index[train]]:
    rate=fit(features,train&(s.index!=i))
    if i==-1:assert np.allclose(rate,s.spatial)
    for st,g in a.groupby("station"):
        v=logit(g.lee.to_numpy())
        target=rate[s.station==st].item()
        shift=brentq(lambda b:expit(v+b).mean()-target,-50,50)
        a.loc[g.index,"p"]=expit(v+shift)
    z=a.merge(b,on=["station","utc"],validate="1:1")
    five=z[z.groupby("utc").station.transform("size")==5].groupby("station")[["p","fog"]].mean()
    e=z[z.station.isin(["Aso","Unzen"])]
    e=e[e.groupby("utc").station.transform("size")==2]
    rows.append(["none" if i==-1 else s.name[i],ap(e.fog,e.p),100*e.loc[e.station=="Unzen","p"].mean(),five.p.rank().corr(five.fog.rank()),100*(five.p-five.fog).abs().mean()])
pd.DataFrame(rows,columns="excluded AP unzen rho mae".split()).to_csv("freqout/sensitivity.csv",index=False)
