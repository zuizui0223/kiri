from gate import *
from scipy.stats import spearmanr
r=pd.read_csv('results/thermal_sites.csv',dtype={'key':str})
r=r[r.period=='all'].set_index('key')
d=pd.read_csv('ref/events.csv.gz',parse_dates=['utc'],dtype={'key':str})
assert len(r)==27 and len(d)==1458
d['area']=d.key.map(r.area)
d['season']=(d.month%12)//3
d['cold']=d.month.isin([11,12,1,2,3,4])
d['usable']=d.flag.eq('ok')
m=pd.concat([pd.read_csv(f) for f in glob.glob('qa/*/mask*.csv')]).set_index('i')
assert len(m)==(d.flag=='masked').sum() and (d.loc[m.index,'flag']=='masked').all()
print('QA',len(m),m.masked.count(),m.masked.sum())
d['snow_loss']=m.without_snow.eq(0).reindex(d.index,fill_value=False)
d['cirrus_loss']=m.without_cirrus.eq(0).reindex(d.index,fill_value=False)
d['fill']=m.fill_only.eq(1).reindex(d.index,fill_value=False)
db={}
for f in glob.glob('era/*/prof*.npz'):
 with np.load(f) as p:
  cols={int(y*1440+x):i for i,(y,x) in enumerate(p['col'])}
  for t,v in zip(p['t'],p['val'],strict=True):db[pd.Timestamp(t)]=(v,cols)
# Profiles at 50 m intervals, only columns resolving the station.
grid=np.arange(-2000,3050,50);mid=40
for key,g in d.groupby('key'):
 site=r.loc[key];ids,w=bilinear_corners(np.array([site.x]),np.array([site.y]))
 for i in g.index:
  v,col=db[d.at[i,'utc']]
  val=np.zeros((2,len(grid)));den=np.zeros(len(grid))
  for k,wt in zip(ids.ravel(),w.ravel()):
   h,c,t=v[:,:,col[k]][:,::-1]
   if site.z<=h[0] or site.z>h[-1]:continue
   ok=(grid+site.z>=h[0])&(grid+site.z<=h[-1])
   den+=ok*wt
   for a,b in zip(val,[c,t]):a+=wt*ok*np.interp(grid+site.z,h,b)
  if den[mid]<=.5:continue
  c,t=val/np.where(den>.5,den,np.nan)
  assert abs(c[mid]-d.at[i,'contact'])<.001
  inv=np.max(t[mid+1:mid+11]-t[mid])
  d.loc[i,'inv']=float(inv>=1.)
  if c[mid]>=.1:
   l=h0=mid
   while l>0 and c[l-1]>=.1:l-=1
   while h0<len(grid)-1 and c[h0+1]>=.1:h0+=1
   d.loc[i,'aloft']=grid[h0]
   d.loc[i,'below']=abs(grid[l])
   d.loc[i,'bottom_bound']=float(l==0 or not np.isfinite(c[l-1]))
   d.loc[i,'shallow']=float(grid[h0]<500)
   d.loc[i,'depth_min']=grid[h0]-grid[l]
   d.loc[i,'base_valid']=abs(grid[l]) if not d.at[i,'bottom_bound'] else np.nan
d['has']=d.contact>=.1
d['weight']=d.w*d.usable
d['eff']=d.weight*d.thermal.fillna(0)
d['pp']=100*d.key.map(r.base)*d.eff/(5+d.key.map(r.mass))
d['therm_pp']=100*d.key.map(r.base)*d.weight*(d.thermal-d.optical).fillna(0)/(5+d.key.map(r.mass))
d['regime']=np.select([~d.has,d.inv==1,d.shallow==1],['weak','inversion','shallow'],'deep')
d.to_csv('out/event_diagnostics.csv.gz',index=False)
assert np.max(abs(d.groupby('key').pp.sum()-100*(r.thermal-r.base)))<.00001
for key,b in d.groupby('key'):
 a=b[b.usable]
 f=a[a.has]
 for k,v in dict(snow=b.snow_loss.sum(),cirrus=b.cirrus_loss.sum(),fill=b['fill'].sum(),winter=(b.cold&b.usable).sum(),ncontact=len(f),lost_contact=(b.has&~b.usable).sum(),upper_m=f.aloft.median(),depth_lower_m=f.depth_min.median(),base_m=f.base_valid.median(),nbase=f.base_valid.count(),inv=f.inv.mean(),top_share=(a.weight.max()/a.weight.sum() if a.weight.sum() else np.nan),neff=(a.weight.sum()**2/(a.weight**2).sum() if a.weight.sum() else 0),max_scene=a.pp.abs().max(),delta=a.pp.sum(),thermal_only=a.therm_pp.sum()).items():r.loc[key,k]=v
 for name,mask in {'cold':a.cold,'warm':~a.cold,'inversion':a.inv==1,'shallow':a.shallow==1,'deep':a.shallow==0,'weak':~a.has}.items():r.loc[key,'pp_'+name]=a.loc[mask,'pp'].sum()
 # balance seasonal correction contributions with an equal seasonal prior
 s=a.groupby('season')[['weight','eff']].mean().reindex(range(4))
 r.loc[key,'seasons']=s.weight.count()
 r.loc[key,'balanced']=r.loc[key,'base']*(1+s.eff.mean()/(5/len(a)+s.weight.mean()))
for area,a in r.groupby('area'):
 e=100*(a.base-a.fog);u=a.delta
 r.loc[a.index,'mse_change']=((e-e.mean()+u-u.mean())**2-(e-e.mean())**2)/len(a)
for area,a in d.groupby('area'):
 print('mask',area,len(a),a.usable.sum(),a.snow_loss.sum(),a.cirrus_loss.sum(),a['fill'].sum(),a.has.sum(),(a.has&a.usable).sum())
obs=pd.read_csv('obs/hourly.csv.gz',parse_dates=['t'],dtype={'id':str})
obs=obs[obs.id.isin(r.index)&obs.dep.notna()&~obs.rain].copy()
obs=obs[((obs.t.dt.hour+(obs.LONGITUDE/15).round())%24).between(9,11)]
obs['fog']=(obs.vis<1000)&obs.fg
obs['low']=obs.vis<1000
obs['humid']=obs.low&obs.dep.between(-.5,1)
obs['month']=obs.t.dt.month
obs['hr']=obs.t.dt.hour
assert (obs.groupby('id').fog.mean()-r.fog).abs().max()<1e-7
r['month_fog']=obs.groupby(['id','month']).fog.mean().groupby(level=0).mean()
r['coded_share']=r.fog/r.low
r['season_obs']=obs.groupby(['id','month']).fog.mean().reindex(pd.MultiIndex.from_frame(d[d.usable][['key','month']].rename(columns={'key':'id'}))).groupby(level=0).mean()
r['year1']=obs[obs.t.dt.year==2023].groupby('id').fog.mean()
r['year2']=obs[obs.t.dt.year==2024].groupby('id').fog.mean()
rows=[];flips=[];influence=[]
for area,a in r.groupby('area'):
 sub=d[d.area==area]
 models={'base':a.base,'optical':a.optical,'thermal':a.thermal,'balanced':a.balanced}
 for name,mask in {'nosep':sub.month!=9,'no_sep_shallow':~((sub.month==9)&(sub.regime=='shallow')),'noinv':sub.inv!=1,'noshallow':sub.shallow!=1,'nodeep':sub.shallow!=0,'warm':~sub.cold,'cold':sub.cold,'nopeak':~sub.index.isin(sub.groupby('key').pp.apply(lambda v:v.abs().idxmax()).values)}.items():
  t=sub.loc[mask].groupby('key')[['eff','weight']].sum().reindex(a.index,fill_value=0)
  models[name]=a.base*(1+t.eff/(5+t.weight))
 for target in ['fog','month_fog','humid','low','year1','year2','season_obs']:
  y=a[target]
  for name,x in models.items():
   if target!='fog' and name not in ['base','thermal']:continue
   rows.append([area,target,name,100*(x-y).std(ddof=0),spearmanr(x,y).statistic])
 for ix,i in enumerate(a.index):
  aa=a.drop(i)
  influence.append([area,i,a.loc[i,'name'],100*((aa.thermal-aa.fog).std(ddof=0)-(aa.base-aa.fog).std(ddof=0)),spearmanr(aa.thermal,aa.fog).statistic-spearmanr(aa.base,aa.fog).statistic])
  for j in a.index[ix+1:]:
   def diff(k):return a.loc[i,k]-a.loc[j,k]
   if diff('base')*diff('thermal')>=0:continue
   if diff('thermal')<0:u,v=j,i
   else:u,v=i,j
   instability=[]
   for yr in range(2017,2026):
    t=sub[sub.year!=yr].groupby('key')[['weight','eff']].sum()
    x=a.base*(1+t.eff/(5+t.weight))
    instability.append(int(x[u]>x[v]))
   flips.append([area,a.loc[u,'name'],a.loc[v,'name'],sum(instability),*[(1 if k.startswith('pp_') else 100)*(a.loc[u,k]-a.loc[v,k]) for k in ['fog','humid','low','year1','year2','base','optical','thermal','pp_cold','pp_warm','pp_inversion','pp_shallow','pp_deep','pp_weak']]])
def save(name,df):df.to_csv('out/'+name+'.csv',index=False,float_format='%.6f')
save('station',r.reset_index())
save('metrics',pd.DataFrame(rows,columns=['area','target','model','rmse','rho']))
save('influence',pd.DataFrame(influence,columns=['area','key','name','delta_rmse','delta_rho']))
save('flips',pd.DataFrame(flips,columns='area ranked_higher ranked_lower retained_of_9 fog humid low y23 y24 base optical thermal cold warm inv shallow deep weak'.split()))
daily=d[d.pp!=0].copy()
daily['station']=daily.key.map(r.name)
save('largest',daily.loc[daily.groupby('key').pp.apply(lambda x:x.abs().idxmax()),['area','key','station','utc','scene','pp','therm_pp','contact','upper','aloft','depth_min','inv','regime']])

# Remove calendar months, years or acquisition days jointly at all stations.
effects=[];parts=[]
for area,a in r.groupby('area'):
 sub=d[d.area==area]
 err=(a.base-a.fog)*100
 adj=a.delta
 alpha=(2*(err-err.mean())+adj-adj.mean())/len(a)
 sub=sub.copy()
 sub['mse']=sub.pp*sub.key.map(alpha)
 assert abs(sub.mse.sum()-a.mse_change.sum())<1e-6
 sub['sep_regime']=[('sep_' if m==9 else 'other_')+k for m,k in zip(sub.month,sub.regime)]
 for source in ['month','regime','year','sep_regime']:
  for label,f in sub.groupby(source):
   parts.append([area,source,label,len(f),int(f.usable.sum()),int((f.weight>0).sum()),f.mse.sum()])
 base_rmse=err.std(ddof=0)
 base_rho=spearmanr(a.base,a.fog).statistic
 for source in ['month','year','day']:
  labels=sub.utc.dt.date if source=='day' else sub[source]
  for label,f in sub.groupby(labels):
   if source=='day' and not f.weight.sum():continue
   t=sub.drop(f.index).groupby('key')[['weight','eff']].sum()
   x=(a.base*(1+t.eff/(5+t.weight))).reindex(a.index)
   assert x.index.equals(a.fog.index)
   effects.append([area,source,str(label),len(f),f.mse.sum(),100*(x-a.fog).std(ddof=0)-base_rmse,spearmanr(x,a.fog).statistic-base_rho])
save('parts',pd.DataFrame(parts,columns='area source label n valid positive_weight delta_mse'.split()))
fx=pd.DataFrame(effects,columns='area source label n delta_mse delta_rmse_after delta_rho_after'.split())
daily=fx[fx.source=='day']
save('drop',pd.concat([fx[fx.source!='day'],daily.loc[daily.groupby('area').delta_mse.apply(lambda x:x.abs().nlargest(5).index.tolist()).explode().tolist()]]))
for area,a in daily.groupby('area'):
 print('day-check',area,len(a),(a.delta_rmse_after>0).sum(),(a.delta_rho_after<0).sum())
