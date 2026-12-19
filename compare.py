from gate import *
from scipy.stats import spearmanr
assert len(glob.glob('era/*/*.npz'))==14
db=profiles('era/*/*.npz')
t=pd.read_csv('era/passlist/index.csv',dtype={'key':str},parse_dates=['utc'])
assert set(t.utc.unique())==set(db)
base=pd.concat([pd.read_csv(k+'/baseline.csv',dtype={'key':str}) for k in ['base','alp']])
sites=pd.read_csv('era/passlist/sites.csv',dtype={'key':str})
d=sites.merge(base[['key','strict','cif_day','cif_annual','below_lowest_level_share']],on='key',validate='one_to_one')
assert len(d)==25
events=[]
for i,row in d.iterrows():
 key=row.key
 f,=glob.glob('pts/*/'+key+'S.csv.gz')
 a=pd.read_csv(f)
 cat=pd.read_csv(f.replace('S.csv.gz','Scatalog.csv')).set_index('date')
 index=t[t.key==key].set_index('date')
 for date in a:
  assert cat.loc[date,'id']==index.loc[date,'scene']
  utc=index.loc[date,'utc']
  cf,upper,den=contact(*db[utc],d.loc[[i]])
  val=a[date].values
  events.append([key,date,utc,cf[0],upper[0],den[0],val[0],np.nanmean(val[1:]),np.isfinite(val[1:]).sum()])
e=pd.DataFrame(events,columns=['key','date','utc','contact','upper','resolved_weight','station','cell','valid'])
e['delta']=e.station-e.cell
e.to_csv('out/events.csv',index=False)
d['area']=np.select([d.x>100,d.x<0],['Japan','Tenerife'],'Alps')
d['sector']=np.where(d.area=='Alps',np.where(d.x<11.5,'W','E'),np.where(d.x<138.5,'W','E'))
for i,row in d.iterrows():
 b=e[e.key==row.key]
 d.loc[i,'dates']=len(b)
 d.loc[i,'resolved']=b.contact.count()
 for k,ok in {'raw':b.station.notna(),'gate':b.contact>=.1,'lowonly':(b.contact>=.1)&(b.upper<.5),'high':b.contact>=.3,'full':(b.contact>=.1)&(b.resolved_weight>.9999)}.items():
  if k=='gate':
   for year in ['2023','2024']:
    mask=ok & b.date.str.startswith(year)
    d.loc[i,'gate'+year]=adjust(row.cif_day,b.delta.values,mask.values)
  d.loc[i,k+'_n']=ok.sum()
  d.loc[i,k]=adjust(row.cif_day,b.delta.values,ok.values)
  d.loc[i,k+'_yr']=adjust(row.cif_annual,b.delta.values,ok.values)
d.to_csv('out/stations.csv',index=False)
print(d[['key','area','strict','dates','resolved','gate_n','fog','humid','cif_day','gate']].round(4).to_string(index=False))
def scores(a,target,feature,split):
 y=a[target].to_numpy()*100
 p=a[feature].to_numpy()*100
 g=a.sector.values if split else np.zeros(len(a))
 err=p-y
 for k in np.unique(g):
  j=g==k
  err[j]-=err[j].mean()
 i,j=np.triu_indices(len(a),1)
 take=(g[i]==g[j])&(y[i]!=y[j])
 u=np.sign((p[i]-p[j])*(y[i]-y[j]))[take]
 return [np.mean(err**2)**.5, (u>0).sum()+.5*(u==0).sum(),len(u),np.nan if split else spearmanr(y,p).statistic]
rows=[]
for tag,a in [('strict',d[(d.area=='Alps')&d.strict]),('alps_all',d[d.area=='Alps']),('jp_relaxed',d[d.area=='Japan']),('tenerife_relaxed',d[d.area=='Tenerife'])]:
 a=a.dropna(subset=['cif_day','gate','humid','fog'])
 for target in ['fog','humid','low']:
  for split in [False,True]:
   if len(a)<4:continue
   for feature in ['cif_day','raw','gate','lowonly','high','full','cif_annual','gate_yr','gate2023','gate2024']:
    vals=scores(a,target,feature,split)
    row=[tag,target,int(split),feature,len(a),*np.round(vals,5)]
    rows.append(row)
    if tag=='strict' or (not split and target=='humid' and feature in ('cif_day','gate')):print(*row)
   if tag=='strict' and not split:
    ds=[]
    for i in a.index:
     sub=a.drop(i)
     v,w=[scores(sub,target,f,False) for f in ['cif_day','gate']]
     ds.append([w[0]-v[0],w[3]-v[3]])
    y=a[target].values*100
    p=a.cif_day.values*100;q=a.gate.values*100
    flips=(np.arange(2**len(a))[:,None]>>np.arange(len(a)))&1
    P=np.where(flips,p,q);Q=np.where(flips,q,p)
    from scipy.stats import rankdata
    def rho(x):
     r=rankdata(x,axis=1);s=rankdata(y)
     return ((r-r.mean(1,keepdims=True))@(s-s.mean()))/len(y)/r.std(1)/s.std()
    for metric,diff in [('rmse',(P-y).std(1)-(Q-y).std(1)),('rho',rho(P)-rho(Q))]:
     print('swap',target,metric,diff[0],(abs(diff)>=abs(diff[0])-1e-10).mean())
    print('drop-one',target,np.min(ds,0),np.max(ds,0))
pd.DataFrame(rows,columns=['area','target','sector_split','model','n','centered_rmse_pp','correct','pairs','spearman']).to_csv('out/scores.csv',index=False)
h=pd.read_csv('hourly/hourly.csv.gz',dtype={'id':str},parse_dates=['t'])
h=h[(~h.rain)&h.dep.notna()&h.t.dt.hour.between(8,10)].copy()
h['fog']=(h.vis<1000)&h.fg
h['humid']=(h.vis<1000)&h.dep.between(-.5,1)
res=[]
for y in [2023,2024]:
 a=d[(d.area=='Alps')&d.strict].drop(columns=['fog','humid']).merge(h[h.t.dt.year==y].groupby('id').agg(fog=('fog','mean'),humid=('humid','mean'),nobs=('fog','size'),months_seen=('t',lambda x:x.dt.month.nunique())),left_on='key',right_index=True)
 a=a[(a.nobs>=100)&(a.months_seen>=10)]
 for outcome in ['fog','humid']:
  for feature in ['cif_day','gate'+str(4047-y)]:
   r=[y,outcome,feature,len(a),*np.round(scores(a,outcome,feature,False),5)]
   print('transfer',*r);res.append(r)
pd.DataFrame(res,columns=['obs_year','target','model','n','centered_rmse_pp','correct','pairs','spearman']).to_csv('out/transfer.csv',index=False)
