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
 for how in ['gate','all']:
  scores=[]
  for year in ['2023','2024']:
   select=data.columns.str.startswith(year)
   mask=(ok if how=='gate' else np.isfinite(delta))&select[:,None]
   changes=adjust(m,delta,mask)
   for k in np.unique(cell[use]):
    j=use&(cell==k)
    if changes[j].sum()>0:changes[j]*=m[j].sum()/changes[j].sum()
   scores.append((changes-m,mask.sum(0)))
  for minimum in [1,5]:
   take=use&(scores[0][1]>=minimum)&(scores[1][1]>=minimum)
   x,y=[s[0][take] for s in scores]
   if take.sum()<15:continue
   r=spearmanr(x,y).statistic
   blocks=np.round(d.x.values[take]*30)*10000+np.round(d.y.values[take]*30)
   rr=[spearmanr(x[blocks!=k],y[blocks!=k]).statistic for k in np.unique(blocks) if (blocks!=k).sum()>10]
   row=[region,how,minimum,len(x),round(float(r),4),round(float(min(rr)),4),round(float(max(rr)),4)]
   print(*row);rows.append(row)
 pd.DataFrame(rows,columns=['site','gate','min','n','rho','drop_min','drop_max']).to_csv('out/'+region+'.csv',index=False)
