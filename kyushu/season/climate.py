import pandas as pd,numpy as np
q=pd.read_csv('season/local.csv.gz')
v,p=[np.load(k+'.npz') for k in ['vpd','ppt']]
assert str(v['units'])=='kPa' and str(p['units'])=='mm'
for a in [v,p]:
 assert np.array_equal(a['time'].astype('datetime64[M]'),np.datetime64('1991-01')+np.arange(360))
 for k in ['lat','lon']:assert np.array_equal(a[k],v[k])
i=np.abs(q.y.values[:,None]-v['lat']).argmin(1)
j=np.abs(q.x.values[:,None]-v['lon']).argmin(1)
V,P=[d['x'][:,i,j].T.reshape(-1,30,12) for d in [v,p]]
valid=np.isfinite(V+P).all((1,2))
print('excluded',sum(~valid))
q=q[valid].copy();V=V[valid];P=P[valid]
m=q[['m'+str(k) for k in range(1,13)]].values
assert np.isfinite(m).all()
vm,pm=V.mean(1),P.mean(1)
ii=np.arange(len(q));high=vm.argmax(1);low=pm.argmin(1)
q['climcell']=i[valid]*1000+j[valid]
q['peakmonth']=high+1;q['minmonth']=low+1
q['vmax']=vm[ii,high];q['pmaxv']=pm[ii,high]
q['mpeak']=m[ii,high];q['mmin']=m[ii,low]
q['vminp']=vm[ii,low];q['pmin']=pm[ii,low]
q['vavg']=vm.mean(1);q['pavg']=pm.mean(1)
q['extreme']=np.sort(V[ii,:,high],axis=1)[:,-3:].mean(1)
q['stress']=np.sort(V.mean(2),axis=1)[:,-3:].mean(1)
q['major']=q.datasetKey.str.startswith('848f7570');q['early']=q.year.le(2010)
q['summer']=vm[:,5:9].mean(1)
q['msummer']=m[:,5:9].mean(1)
q['psummer']=pm[:,5:9].mean(1)
q.to_csv('season/env.csv.gz',index=False)
a=q.drop_duplicates(['region','climcell']).groupby(['region','peakmonth','minmonth']).size().rename('cells')
print(a);a.to_csv('season/months.csv')
