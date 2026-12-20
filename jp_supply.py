import numpy as np,pandas as pd,os,glob
os.makedirs('out',exist_ok=True)
for year in ['24','25']:
 d=pd.read_csv('input/annual'+year+'.csv.gz',parse_dates=['utc'])
 paths={os.path.basename(p)[:10]:p for p in glob.glob('env'+year+'/**/*.npz',recursive=True)}
 for t,g in d.groupby('utc'):
  with np.load(paths[t.strftime('%Y%m%d%H')]) as p:
   x=p['x'];y=p['y'];a=p['data']
   ux=g.u.to_numpy()/np.maximum(g.speed.to_numpy(),.01)
   uy=g.v.to_numpy()/np.maximum(g.speed.to_numpy(),.01)
   flux=[]
   for km in [25,50,75]:
    X=g.lon.values-ux*km/(111*np.cos(np.radians(g.lat.values)))
    Y=g.lat.values-uy*km/111
    i=abs(y[:,None]-Y).argmin(0);j=abs(x[:,None]-X).argmin(0)
    td=a[1,i,j]-273.15
    e=611.2*np.exp(17.67*td/(td+243.5))
    q=1000*.622*e/(a[5,i,j]-.378*e)
    flux.append(q*np.maximum(0,ux*a[2,i,j]+uy*a[3,i,j]))
   d.loc[g.index,'supply']=np.mean(flux,axis=0)
 assert d.supply.notna().all()
 print(year,len(d),d.supply.describe())
 d.to_csv('out/jp'+year+'.csv.gz',index=False)
