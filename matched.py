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
 from scipy.stats import spearmanr
 rows=[]
 rng=np.random.default_rng(20261219)
 cond=[];ref=[];null=[]
 for year in ['2023','2024']:
  select=data.columns.str.startswith(year)
  mask=ok&select[:,None]
  def change(g):
   changes=adjust(m,delta,g)
   for k in np.unique(cell[use]):
    j=use&(cell==k)
    if changes[j].sum()>0:changes[j]*=m[j].sum()/changes[j].sum()
   return changes-m
  full=np.isfinite(delta)&select[:,None]
  cond.append((change(mask),mask.sum(0)))
  ref.append(change(full))
  # Shared random day ordering, retain each pixel's contact count.
  draws=[]
  for i in range(199):
   perm=rng.permutation(len(delta))
   take=full[perm]&(np.cumsum(full[perm],axis=0)<=mask.sum(0))
   draws.append(change(take[np.argsort(perm)]))
  null.append(np.array(draws))
 for minimum in [1,5]:
  use2=use&(cond[0][1]>=minimum)&(cond[1][1]>=minimum)
  def corr(a,b):return float(spearmanr(a[use2],b[use2]).statistic)
  c=corr(cond[0][0],cond[1][0])
  control=[corr(a,b) for a,b in zip(*null)]
  row=[region,minimum,use2.sum(),corr(*ref),c,*np.quantile(control,[.025,.5,.975])]
  print(*row);rows.append(row)
 pd.DataFrame(rows,columns=['region','min','n','all','gate','random025','random50','random975']).to_csv('out/'+region+'.csv',index=False)
