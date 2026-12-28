import pandas as pd,numpy as np,sys
p=sys.argv[1]
a=pd.read_csv(p+'/ranges.csv')
out=[]
for b in ['V17','satellite','V18']:
 r=a[a.model==b].set_index('area')
 for k,w in a.groupby('model'):
  d=(w.set_index('area')[['mae','rho']]-r[['mae','rho']]).to_numpy()
  h=d[np.random.default_rng(170).integers(len(d),size=(10000,len(d)))].mean(1)
  l,u=np.quantile(h,[.025,.975],axis=0)
  out.append(dict(ref=b,model=k,joint=((d[:,0]<-1e-9)&(d[:,1]>1e-9)).sum(),mae=d[:,0].mean(),lo=l[0],hi=u[0],rho=d[:,1].mean(),rho_lo=l[1],rho_hi=u[1]))
t=pd.DataFrame(out)
print(t.query("ref=='V17' and model in ('scaled','physics','blend')").round(4))
t.to_csv(p+'/paired.csv',index=False)