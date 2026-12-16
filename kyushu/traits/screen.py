import pandas as pd,numpy as np
from scipy.special import expit
from sklearn.metrics import roc_auc_score
q=pd.read_csv('season/env.csv.gz').query("region=='Kyushu'").copy()
d=pd.read_csv('points.csv.gz').query("region=='Kyushu' and quality!='coarse'").dropna(subset=['species'])
# Auxiliary occupied-climate summaries use only grids outside the original panel.
e=d[~d.unit.isin(q.unit)].copy()
v=np.load('vpd.npz');i=np.abs(e.y.values[:,None]-v['lat']).argmin(1);j=np.abs(e.x.values[:,None]-v['lon']).argmin(1)
e['clim']=i*1000+j
e['stress']=v['x'][:,i,j].T.reshape(-1,30,12).mean(1).max(1)
e=e.dropna(subset=['stress']).drop_duplicates(['species','clim'])
for k in range(12):
 q['s'+str(k)]=q[['m'+str(i) for i in range(1,13)]].to_numpy()[np.arange(len(q)),(q.peakmonth-1+k)%12]
cols='x y z major early tpi slope north east vmax pmaxv annual'.split()+['s'+str(k) for k in range(12)]
def fit(X,y):
 # independent L2 Newton fits over 12 monthly shifts, C=.1
 B=np.zeros((len(X),X.shape[2]));P=np.eye(X.shape[2])*10;P[0,0]=0
 T=X.transpose(0,2,1)
 for step in range(60):
  p=expit((X@B[:,:,None])[:,:,0])
  grad=(T@(p-y)[:,:,None])[:,:,0]+B@P
  if abs(grad).max()<1e-7:break
  H=(T*(p*(1-p))[:,None,:])@X+P
  B-=np.linalg.solve(H,grad[:,:,None])[:,:,0]
 else:raise RuntimeError('fit')
 return B
def evaluate(sp):
 a=q[q.species!=sp]
 b=a.groupby('unit').agg(dict(species='nunique',key='size',**{k:'mean' for k in cols}))
 t=d[d.species==sp]
 y=b.index.isin(t.unit).astype(int)
 G=(np.floor(b.x*2)*1000+np.floor(b.y*2)).to_numpy()
 if y.sum()<20 or len(set(G[y==1]))<5:return
 A=np.c_[b.x,b.y,b.z,b.z**2,np.log1p(b.species),np.log1p(b.key),b.major,b.early,b.tpi,b.slope,b.north,b.east,np.log1p(b.pmaxv),b.vmax,b.annual,b[cols[-12:]]]
 pred=np.zeros((len(b),14));slopes=[];co=[]
 for g in np.unique(G):
  tr=G!=g;sd=A[tr].std(0)
  X=(A-A[tr].mean(0))/np.where(sd>1e-10,sd,1)
  h=X[:,13];base=np.c_[np.ones(len(X)),X[:,:14],h*h,X[:,2]*h,X[:,3]*h]
  m=X[:,14:].T
  R=np.concatenate([np.broadcast_to(base,(13,*base.shape)),np.stack([m,m*m,m*h],axis=2)],axis=2)
  B=fit(R[:,tr],y[tr])
  pred[~tr,1:]=expit((R[:,~tr]@B[:,:,None])[:,:,0].T)
  pred[~tr,0]=expit(base[~tr]@fit(base[None,tr],y[tr])[0])
  co.append(B[1,-1]);slopes.extend((B[1,-3]+2*m[1]*B[1,-2]+h*B[1,-1])[~tr])
 loss=-np.log(np.clip(np.where(y[:,None],pred,1-pred),1e-15,1))
 gain=100*(1-loss.mean(0)[1:]/loss.mean(0)[0])
 ext=e[e.species==sp].stress
 rows.append([sp,t.family.iloc[0],len(b),sum(y),len(set(G[y==1])),len(ext),ext.median(),ext.quantile(.9),roc_auc_score(y,pred[:,0]),roc_auc_score(y,pred[:,2]),gain[0],gain[1],gain[1]-gain[0],gain[1]-np.mean(gain[2:]),1+sum(gain[2:]>gain[1]),np.mean(co),np.mean(np.array(slopes)>0),*gain[2:]])
rows=[]
for sp,n in d[d.unit.isin(q.unit)].groupby('species').unit.nunique().items():
 if n>=20:evaluate(sp)
r=pd.DataFrame(rows,columns='taxon family n cases blocks outside_cells outside_median outside_q90 auc_base auc_peak annual peak vs_annual vs_shifts rank interaction pos_slope_fraction'.split()+['shift'+str(i) for i in range(1,12)])
r.to_csv('traits/screen.csv',index=False)
print(len(r));print(r.nlargest(10,'peak').iloc[:,:17].round(3).to_string(index=False))
