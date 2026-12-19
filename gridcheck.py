from gate import *
assert len(glob.glob("era/*/*.npz"))==10
db=profiles('era/*/*.npz')
t=pd.read_csv(sorted(glob.glob('era/*/index.csv'))[0],parse_dates=['utc'])
base=pd.read_csv('base/baseline.csv')
for region in ['Japan','Taiwan','Tenerife']:
 d=base[base.key==region].reset_index(drop=True)
 data=pd.read_csv('maps/optical-'+region+'/S.csv.gz')
 times=t[t.key==region].set_index('date').utc
 m=d.cif_day.to_numpy()
 use=d.strict.values&(d.z.values>=300)
 cell=np.rint(d.x.values*4)+1440*np.rint(d.y.values*4)
 cfs=[];deltas=[]
 for date in data:
  cf,up,den=contact(*db[times[date]],d)
  s=data[date].values
  delta=np.full(len(d),np.nan)
  for k in np.unique(cell[use]):
   j=(cell==k)&use&np.isfinite(s)
   if j.sum()>=10:delta[j]=s[j]-s[j].mean()
  cfs.append(cf);deltas.append(delta)
 cf=np.array(cfs);delta=np.array(deltas)
 ok=(cf>=.10)&np.isfinite(delta)
 new=adjust(m,delta,ok)
 for k in np.unique(cell[use]):
  j=use&(cell==k)
  new[j]*=m[j].sum()/new[j].sum() if new[j].sum()>0 else 1
  assert abs(new[j].mean()-m[j].mean())<1e-8
 d['n_contact']=ok.sum(0);d['corrected']=np.where(use,new,np.nan)
 d.to_csv('out/'+region+'.csv',index=False)
 print(region,use.sum(),np.median(ok.sum(0)[use]),np.percentile(abs(new[use]-m[use])*100,[50,90]),np.corrcoef(new[use],m[use])[0,1])
