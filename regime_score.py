import pandas as pd,numpy as np,os,glob
from scipy.special import expit
from scipy.stats import spearmanr
from pathlib import Path
os.makedirs('out',exist_ok=True)
def solar_elevation(t: pd.Timestamp, lon, lat):
    g = 2 * np.pi / 365 * (t.day_of_year - 1 + (t.hour + t.minute / 60 - 12) / 24)
    eq = 229.18 * (.000075 + .001868 * np.cos(g) - .032077 * np.sin(g) - .014615 * np.cos(2 * g) - .040849 * np.sin(2 * g))
    dec = (.006918 - .399912 * np.cos(g) + .070257 * np.sin(g) - .006758 * np.cos(2 * g) + .000907 * np.sin(2 * g)
           - .002697 * np.cos(3 * g) + .00148 * np.sin(3 * g))
    ha = np.deg2rad((t.hour * 60 + t.minute + eq + 4 * np.asarray(lon)) / 4 - 180)
    p = np.deg2rad(np.asarray(lat))
    return np.rad2deg(np.arcsin(np.clip(np.sin(p) * np.sin(dec) + np.cos(p) * np.cos(dec) * np.cos(ha), -1, 1)))


from scipy.cluster.hierarchy import linkage,fcluster
from scipy.spatial.distance import squareform
from spread_lock import features
import json
def groups(df,radius,era):
 for _,g in df.groupby('yr' if era else 'panel'):
  if len(g)<3:continue
  la,lo=np.radians(g.y.values),np.radians(g.x.values)
  dist=12742*np.arcsin(np.sqrt(np.sin((la[:,None]-la)/2)**2+np.cos(la[:,None])*np.cos(la)*np.sin((lo[:,None]-lo)/2)**2))
  labels=fcluster(linkage(squareform(dist,checks=False),method='complete'),radius,criterion='distance')
  for _,sub in g.groupby(labels):
   if len(sub)>=3:yield sub.sort_values(['sat','key'])
cols='cb_sd elev_range ratio duration concentration contrast wind_relief simultaneous freq_sd'.split()
def aggregate(g):
 idx=g.key.tolist()
 e=site.loc[idx]
 zrange=np.ptp(g.z.values)
 cb=e.cb.mean()
 sub=cloud.loc[idx].dropna(axis=1)
 assert sub.shape[1]>0
 share=sub.mean(axis=0)
 sync=share[share>0].mean() if (share>0).any() else 0.
 return [cb,zrange,zrange/(100+cb),e.duration.mean(),e.conc.mean(),e.contrast.mean(),(e.conc*e.contrast).mean(),sync,sub.mean(axis=1).std(ddof=0)]
saved=Path('results/regime_design.csv')
if not saved.exists():
 train=[]
 for panel in ['rank','persist','spread']:
  pat=panel+'_points_*.csv' if panel!='spread' else 'spread_sites.csv'
  df=pd.concat([pd.read_csv(p,dtype={'key':str}) for p in sorted(Path('results').glob(pat))])
  if panel!='spread':df=df[df.period=='day']
  train.append(df.assign(panel=panel))
 train=pd.concat(train,ignore_index=True)
 def read(root,pat,**kw):
  return pd.concat([pd.read_csv(p,**kw) for p in sorted(Path(root).rglob(pat))],ignore_index=True)
 new=read('test','eligible.csv',dtype={'key':str})
 h=pd.concat([read(root,'paths.csv',dtype={'station':str}) for root in ['test','terrain']]).rename(columns={'station':'key'})
 assert not h.duplicated(['key','angle30']).any()
 new=new.join(h.groupby('key')[['h30','relief']].mean(),on='key')
 print('QC',len(new),new.sep.min(),(new.relief>=300).sum())
 new['gap']=(new.z-new.h30).abs()
 new=new[(abs(new.z-new.h30)<=100)&(new.relief>=300)].assign(panel='test',base=lambda t:t.cif_day)
 assert new.sep.min()>10 and set(new.key).isdisjoint(train.key)
 d=pd.concat([train,new],ignore_index=True).sort_values('key')
 assert d.key.is_unique
 x=read('test','env*.csv.gz',dtype={'key':str},parse_dates=['t'])
 print('SITES',len(new),len(train),x.key.nunique())
 x=x.merge(d[['key','x','y','z']],on='key',validate='many_to_one').sort_values(['key','t']).reset_index(drop=True)
 assert len(x)==len(d)*576 and x.groupby('key').size().eq(576).all() and not x.duplicated(['key','t']).any()
 x['day']=False
 for t,f in x.groupby('t'):
  x.loc[f.index,'day']=solar_elevation(t,f.x,f.y)>0
 x['sat']=expit((1-(x['T']-x.D-4.5*((x.z-x.h)/1000).clip(-1,1)))/.5)
 inv=x.upper>x['T']
 start=inv&(~inv.shift(fill_value=False)|x.key.ne(x.key.shift())|x.t.diff().ne(pd.Timedelta(hours=1)))
 duration=inv.groupby(x.key).sum()/start.groupby(x.key).sum().clip(lower=1)
 x=x[x.day].copy()
 x['angle30']=(np.rint(np.degrees(np.arctan2(x.V,x.U))/5).astype(int)%72)*5
 wind=h[['key','angle30','net']].copy()
 opp=wind.assign(angle30=(wind.angle30+180)%360).rename(columns={'net':'opp'})
 before=len(x)
 x=x.merge(wind,on=['key','angle30'],validate='many_to_one').merge(opp,on=['key','angle30'],validate='many_to_one')
 assert len(x)==before and x.key.nunique()==len(d)
 speed=np.hypot(x.U,x.V)
 x['ux']=(x.U/speed).where(speed>=1)
 x['uy']=(x.V/speed).where(speed>=1)
 x['diff']=(x.net-x.opp).where(speed>=1)
 x['lowbase']=(x.cbh+x.h).where(x.lcc>=.1)
 x['immersed']=((x.lcc>=.5)&(x.z>=x.lowbase)).astype(float)
 x.loc[x.cbh.isna()&(x.lcc>=.5),'immersed']=np.nan
 print('CLOUD',x.cbh.describe().to_dict(),x.lowbase.notna().mean(),x.immersed.isna().mean())
 cloud=x.pivot(index='key',columns='t',values='immersed')
 site=x.groupby('key').agg(cb=('lowbase','std'),ux=('ux','mean'),uy=('uy','mean'),exposure=('diff','mean'),sat=('sat','mean'))
 site['duration']=duration
 site['conc']=np.hypot(site.ux,site.uy)
 site['contrast']=site.exposure.abs()
 print('MISSING',site.isna().sum().to_dict())
 good=site.dropna().index
 d=d[d.key.isin(good)].copy()
 d['sat']=d.key.map(site.sat)
 designs=[];sets=[]
 for panel,radius,df,era in [('train',125,d[d.panel!='test'],False),('main',125,d[(d.panel=='test')&(d.z>=300)],False),('wide',250,d[(d.panel=='test')&(d.z>=300)],False),('lower',125,d[d.panel=='test'],False),('high',125,d[(d.panel=='test')&(d.z>=500)],False),('same',125,d[(d.panel=='test')&(d.z>=300)],True)]:
  for gid,g in enumerate(groups(df,radius,era)):
   designs.append([panel,gid,len(g),g.fog.std(ddof=0)*100,*aggregate(g)])
   if panel!='train':sets.append(g.assign(group=gid,subset=panel))
 design=pd.DataFrame(designs,columns=['subset','group','n','sd']+cols)
 data=pd.concat(sets)[['subset','group','key','x','y','z','yr','relief','base','sat','fog','sep','n','gap'] if 'gap' in sets[0] else ['subset','group','key','x','y','z','yr','relief','base','sat','fog','sep','n']]
 for key,tab in [('DESIGN',design),('DATA',data)]:
  print(key);print(tab.to_csv(index=False,float_format='%.15g'));print('END'+key)
else:
 design=pd.read_csv(saved)
 data=pd.read_csv('results/regime_data.csv',dtype={'key':str})

design.to_csv('out/design.csv',index=False)
data.to_csv('out/data.csv',index=False)
assert design.notna().all().all()
train=design[design.subset=='train']
print('TRAIN',len(train),train.n.sum(),train[cols].std().to_dict())
assert len(train)>10 and train[cols].std().min()>0
X=np.log1p(design[cols].values)
tr=design.subset.eq('train').values
Z=(X-X[tr].mean(0))/X[tr].std(0)
Y=np.log1p(train.sd.values)
beta=np.linalg.solve(Z[tr].T@Z[tr]+10*np.eye(len(cols)),Z[tr].T@(Y-Y.mean()))
design['target']=np.maximum(0,np.expm1(Y.mean()+Z@beta))
print('BETA',dict(zip(cols,beta.tolist())))
old=json.loads(Path('results/spread_lock.json').read_text())
rows=[];pred=[]
for (panel,gid),g in data.groupby(['subset','group']):
 g=g.sort_values(['sat','key'])
 y=g.fog.values*100;b=g.base.values*100
 r=np.sort(b);mu=b.mean()
 a=design[(design.subset==panel)&(design.group==gid)].iloc[0]
 assert abs(np.std(y)-a.sd)<1e-8
 prev=max(0,np.expm1(old['intercept']+np.dot(old['beta'],(features(g)-old['center'])/old['scale'])))
 def rescale(sd,r,mu):
  if r.std()<1e-12:return r
  scale=min(max(.01,sd/r.std()),mu/(mu-r.min()),(100-mu)/(r.max()-mu))
  return mu+scale*(r-mu)
 v=rescale(a.target,r,mu)
 assert abs(v.mean()-mu)<1e-10 and v.min()>-1e-8 and v.max()<100+1e-8
 assert np.array_equal(np.sign(np.diff(r)),np.sign(np.diff(v)))
 block=str(int(g.x.mean()//10))+'/'+str(int(g.y.mean()//10))
 pred.append(g.assign(regime=v/100))
 i,j=np.triu_indices(len(g),1)
 ok=y[i]!=y[j]
 for model,w in [('flat',b*0+mu),('base',b),('rank',r),('previous',rescale(prev,r,mu)),('regime',v)]:
  rho=spearmanr(w,y).statistic if np.ptp(w)>0 and np.ptp(y)>0 else np.nan
  wins=.5+.5*np.sign((w[i]-w[j])*(y[i]-y[j]))
  rows.append([panel,gid,block,model,len(g),np.std(w-y),rho,abs(w.std()-y.std()),w.std(),y.std(),ok.sum(),wins[ok].sum(),abs(mu-w.mean())])
pd.concat(pred).to_csv('out/predictions.csv',index=False)
s=pd.DataFrame(rows,columns='panel gid block model n rmse rho sd_error pred_sd obs_sd pairs wins drift'.split())
s.to_csv('out/groups.csv',index=False)
print('DRIFT',s.drift.max())
print('SUMMARY')
r=s.groupby(['panel','model']).agg(groups=('gid','size'),n=('n','sum'),defined=('rho','count'),rmse=('rmse','mean'),rho=('rho','mean'),sd_error=('sd_error','mean'),pred_sd=('pred_sd','mean'),obs_sd=('obs_sd','mean'),pairs=('pairs','sum'),wins=('wins','sum')).reset_index()
print(r.to_csv(index=False,float_format='%.10g'))
print('ENDSUMMARY')
r.to_csv('out/summary.csv',index=False)
ci=[]
for name,t in s.groupby('panel'):
 a=t[t.model=='regime'].set_index('gid')
 b=t[t.model=='base'].set_index('gid')
 flat=t[t.model=='flat'].set_index('gid')
 print('BOTH',name,((a.rmse<flat.rmse)&(a.rho>b.rho)).sum(),(a.rmse<flat.rmse).sum(),(a.rho>b.rho).sum(),(a.pred_sd>b.pred_sd+1e-9).sum())
 if name=='main':
  print('MAIN');print(t.to_csv(index=False,float_format='%.10g'));print('ENDMAIN')
 for ref in ['flat','base','previous','rank']:
  comp=t[t.model==ref].set_index('gid')
  for k in ['rmse','rho','sd_error']:
   z=(a[k]-comp[k]).dropna()
   if z.empty:continue
   agg=z.groupby(a.block).agg(['sum','size'])
   pick=np.random.default_rng(77).integers(0,len(agg),(10000,len(agg)))
   sims=agg['sum'].values[pick].sum(1)/agg['size'].values[pick].sum(1)
   ci.append([name,ref,k,len(z),len(agg),z.mean(),*np.quantile(sims,[.025,.975])])
ci=pd.DataFrame(ci,columns='panel ref metric n blocks delta lo hi'.split())
ci.to_csv('out/ci.csv',index=False)
print('INTERVALS');print(ci.to_csv(index=False,float_format='%.10g'));print('ENDINTERVALS')
if saved.exists():
 for name,y in [('summary',r),('intervals',ci)]:
  pd.testing.assert_frame_equal(pd.read_csv('results/regime_'+name+'.csv'),y,check_dtype=False,atol=1e-7,rtol=1e-7)
 print('VERIFIED',len(r),len(ci))

# Post hoc, training only. No model selection.
diag=[]
for name,drop in [('full',[]),('without_base_relief',[0,1,2]),('without_inversion',[3]),('without_wind',[4,5,6]),('without_immersion',[7,8])]:
 z=np.delete(Z,drop,axis=1)
 c=np.linalg.solve(z[tr].T@z[tr]+10*np.eye(z.shape[1]),z[tr].T@(Y-Y.mean()))
 targets=np.maximum(0,np.expm1(Y.mean()+z@c))
 for panel in ['main','same','wide']:
  rr=[]
  for i,q in design[design.subset==panel].iterrows():
   g=data[(data.subset==panel)&(data.group==q.group)].sort_values(['sat','key'])
   y=g.fog.values*100
   r=np.sort(g.base.values*100)
   mu=r.mean()
   v=rescale(targets[i],r,mu)
   rr.append([np.std(v-y),abs(v.std()-y.std()),v.std(),y.std()])
  if rr:
   t=np.array(rr)
   diag.append([name,panel,*t.mean(0),spearmanr(t[:,2],t[:,3]).statistic])
diag=pd.DataFrame(diag,columns='fit panel rmse sd_error pred_sd obs_sd sd_rho'.split())
print('CHECKS');print(diag.to_csv(index=False,float_format='%.9g'));print('ENDCHECKS')
diag.to_csv('out/checks.csv',index=False)
