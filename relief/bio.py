from model import *
e=pd.read_csv('events.csv.gz')
a=np.load('../vpd.npz')
obs=pd.read_csv('records.csv')
old=set(obs[obs.cohort=='old'].unit)
metrics=pd.DataFrame(dict(cell=a['cell'],cf_h=(a['cf']>=.25).sum(0),mean_v=a['vpd'].reshape(92,24,-1)[:,:10].mean((0,1))))
allr=[];pr=[];sup=[];tr=[]
for cut in [0,.01,.05]:
 z=e[(e.cut==cut)&(e.kind=='onset')]
 for minctrl in [1,3]:
  u=z[z.n>=minctrl].groupby('cell').agg(relief=('relief','mean'),estimated=('estimated','mean'),n=('relief','size'),strict=('strict','first'))
  u['attempts']=z.groupby('cell').size()
  u['coverage']=u.n/u.attempts
  u=u.reset_index().merge(metrics,on='cell')
  u['cut']=cut;u['minctrl']=minctrl;tr.append(u)
  for condition in ['all','three','strict']:
   if condition!='all' and minctrl>1:continue
   sub=u if condition=='all' else u[u.n>=3] if condition=='three' else u[u.strict]
   d=obs.merge(sub,on='cell',validate='many_to_one')
   # Keep the original grid labels even when only some pixel exposures are estimable.
   orig=obs.groupby(['cohort','unit']).agg(dict(target='max',block='first',key='size',**{k:'mean' for k in ['z','z2','source','share','x','y']}))
   b=orig.join(d.groupby(['cohort','unit'])[['relief','estimated','mean_v','cf_h','coverage','attempts']].mean(),how='inner').reset_index()
   train=b.cohort.eq('old').values
   test=(~train)&~b.unit.isin(old).values
   y=b.target.values
   info=dict(cut=cut,minctrl=minctrl,condition=condition,train=train.sum(),train_pos=y[train].sum(),test=test.sum(),test_pos=y[test].sum(),test_pos_blocks=b[test&(y==1)].block.nunique())
   sup.append(info)
   if y[train].sum()<3 or y[test].sum()<2:continue
   for size in [1,2]:
    g=b.block.map(lambda x:'_'.join(str(int(v)//size) for v in x.split('_')[-2:])).values
    same=np.unique(g[test])[:,None]==g[None,:]
    trn=train&~same;tst=test&same
    if (trn@y).min()<1:continue
    for sp in [0,1]:
     for ef in [0,1]:
      for ctrl,extra in [('base',[]),('counterfactual',['estimated']),('ambient',['mean_v']),('support',['estimated','coverage','attempts'])]:
       cols=['z','z2','share','source','cf_h']+extra+['x','y']*sp+['key']*ef
       p0,_=predict(b[cols].values.astype(float),y,trn,tst)
       p1,beta=predict(b[cols+['relief']].values.astype(float),y,trn,tst)
       def loss(p):return -np.log(np.clip(np.where(y[test],p,1-p),1e-15,1))
       l0,l1=loss(p0),loss(p1)
       allr.append(dict(**info,size=size,space=sp,effort=ef,control=ctrl,gain=100*(1-l1.mean()/l0.mean()),beta=beta,auc0=roc_auc_score(y[test],p0),auc1=roc_auc_score(y[test],p1)))
       if condition=='all' and minctrl==1:
        pr.append(pd.DataFrame(dict(cut=cut,control=ctrl,block=b.block.values[test],target=y[test],l0=l0,l1=l1)))
pd.concat(tr).to_csv('cell.csv',index=False)
pd.DataFrame(sup).to_csv('support.csv',index=False)
pd.concat(pr).to_csv('loss.csv',index=False)
r=pd.DataFrame(allr)
r.to_csv('fits.csv',index=False)
s=r.groupby(['cut','minctrl','condition','control','train','train_pos','test','test_pos']).agg(gain=('gain','median'),wins=('gain',lambda x:(x>0).sum()),tests=('gain','size'),beta=('beta','median'),auc0=('auc0','median'),auc1=('auc1','median')).reset_index()
s.to_csv('bio.csv',index=False)
print(s.query('condition=="all" and minctrl==1').round(4).to_string(index=False))
