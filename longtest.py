from weightcore import *
from gate import contact
files=glob.glob('era/*/prof*.npz')
assert len(files)==15
db={}
for f in files:
 with np.load(f) as p:
  cols={int(y*1440+x):i for i,(y,x) in enumerate(p['col'])}
  for t,v in zip(p['t'],p['val'],strict=True):
   db[pd.Timestamp(t)]=(v,cols)
d=pd.concat([pd.read_csv(f,dtype={'key':str},parse_dates=['utc']) for f in glob.glob('tiles/*/*.csv')],ignore_index=True)
assert len(d)==1944 and set(d.utc)==set(db) and d.key.nunique()==9
print('availability',d.groupby(['sensor','status']).size().to_dict())
d['year']=d.utc.dt.year
for key,a in d.groupby('key'):
 sample=r.loc[[key]]
 for j,utc in zip(a.index,a.utc):
  cf,up,den=contact(*db[utc],sample)
  d.loc[j,['contact','upper','resolved']]=[cf[0],up[0],den[0]]
d['delta']=d.station-d.cell
d.to_csv('out/all_events.csv.gz',index=False)
d=d[d.status=='ok'].copy()
assert d.delta.between(-1,1).all()
print('yearly',d.groupby(['year','sensor']).size().unstack())
obs=pd.read_csv('obs/annual.csv',dtype={'id':str})
obs=obs.merge(r[['x','y','z']],left_on='id',right_index=True,suffixes=('','_ref'))
obs=obs[(obs.n>=100)&(obs.months>=10)&(abs(obs.z-obs.z_ref)<50)&(np.hypot((obs.x-obs.x_ref)*78,(obs.y-obs.y_ref)*111)<2)]
methods=['base','raw','hard','surface','soft','ess']
rows=[]
def report(frame,tag,sensor,target='fog',sector=False):
 for model in methods:
  values=score(frame[target],frame[model],frame.sector.values if sector else None)
  if sector:values[1]=np.nan
  rows.append([tag,sensor,target,int(sector),model,len(frame),*np.round(values,6)])
  if not sector and target=='fog' and (tag in ('all','outside') or (sensor=='SL' and model in ('base','soft'))):
   print('RESULT',*rows[-1])
old=pd.read_csv('ref/events.csv',dtype={'key':str})
a=fit(old)
assert np.allclose(a.hard,r.gate)
report(a,'original','S')
for sensor in ['S','L','SL']:
 b=d[d.sensor.isin(list(sensor))]
 for tag,dates in [('all',range(2017,2026)),('outside',[2017,2018,2019,2020,2021,2022,2025]),('early',range(2017,2023)),('recent',[2023,2024])]:
  sub=b[b.year.isin(dates)]
  a=fit(sub)
  report(a,tag,sensor)
  if tag=='all':
   report(a,tag,sensor,'humid')
   report(a,tag,sensor,'fog',True)
   print('support',sensor,len(b),a.hard_mass.median(),round(a.soft_mass.median(),2),round(a.soft_ess.median(),2))
   a.to_csv('out/pred_'+sensor+'.csv')
  if tag in ('outside','all') and sensor=='SL':diagnostics(a,'fog',tag)
 for yr,frame in obs.groupby('year'):
  if len(frame)<5:continue
  a=fit(b[b.year!=yr]).drop(columns=['fog','humid']).join(frame.set_index('id')[['fog','humid']],how='inner')
  report(a,'omit'+str(yr),sensor)
  report(a,'omit'+str(yr),sensor,'humid')
pd.DataFrame(rows,columns=['period','sensor','target','sector','model','n','rmse_pp','rho','correct','pairs']).to_csv('out/metrics.csv',index=False)
# Disjoint calendar-year sets, exact enumeration up to four years per half.
from itertools import combinations
from scipy.stats import rankdata
summary=[]
years=set(range(2017,2026))
for sensor in ['S','L','SL']:
 b=d[d.sensor.isin(list(sensor))]
 for name,w in weights(b).items():
  def matrix(values):
   return pd.DataFrame(dict(key=b.key,year=b.year,val=values)).groupby(['key','year']).val.sum().unstack().reindex(index=r.index,columns=range(2017,2026)).fillna(0).values
  mass=matrix(w);delta=matrix(w*b.delta)
  for k in [1,2,3,4]:
   ids=list(combinations(sorted(years),k))
   sets=[set(i) for i in ids]
   mask=np.array([[j in s for j in sorted(years)] for s in sets],float)
   M=mask@mass.T
   D=(mask@delta.T)/(5+M)*100*r.cif_day.to_numpy()
   i,j=np.where(np.triu(mask@mask.T==0,1))
   support=(M[i]>0).all(1)&(M[j]>0).all(1)
   i,j=i[support],j[support]
   if not len(i):continue
   R=rankdata(D,axis=1)
   C=np.mean((R[i]-5)*(R[j]-5),axis=1)/R[i].std(1)/R[j].std(1)
   error=np.sqrt(np.mean((D[i]-D[j])**2,axis=1))
   row=[sensor,name,k,len(C),round(float(np.median(C)),4),round(float(np.median(error)),4)]
   summary.append(row)
   if sensor=='SL':print('STABILITY',*row)
pd.DataFrame(summary,columns=['sensor','method','years_per_half','pairs','median_rho','median_difference_rms_pp']).to_csv('out/stability.csv',index=False)
