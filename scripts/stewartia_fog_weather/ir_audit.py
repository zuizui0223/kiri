import pandas as pd,numpy as np
d=pd.read_csv('ir_oof.csv.gz',dtype={'STATION':str})
old=pd.read_csv('paired_metrics.csv')
new=pd.read_csv('ir_metrics.csv')
keys=['run','year','scope']
for method in ['linear','split','equal','moe']:
 x=old[old.model=='sat_'+method].set_index(keys).sort_index()
 y=new[new.model=='mask_'+method].set_index(keys).sort_index()
 assert x.index.equals(y.index)
 for k in ['within_RMSE_pp','MAE_pp','Brier','AUC','correct','hits']:
    assert np.allclose(x[k],y[k],atol=2e-5,equal_nan=True),(method,k)
r=np.random.default_rng(138)
results=[];strata=[]
for (run,yr),b in d.groupby(['run','year']):
 assert not b.duplicated(['STATION','slot']).any()
 g=b.groupby(['region','STATION']).mean(numeric_only=True)
 groups=[np.where(g.index.get_level_values('region')==k)[0] for k in sorted(b.region.unique())]
 ix=[r.choice(u,(5000,len(u))) for u in groups]
 def score(k):
    z=(g[k]-g.fog).values*100
    vals=[z[u] for u in ix]
    return np.sqrt(np.concatenate([(v-v.mean(1,keepdims=True))**2 for v in vals],axis=1).mean(1))
 def br(k):return (b[k]-b.fog)**2
 dates,t=np.unique(b.date,return_inverse=True)
 days=r.integers(len(dates),size=(5000,len(dates)))
 size=np.bincount(t)[days].sum(1)
 for m in ['linear','moe','split','equal']:
    for a,c in [('full','mask'),('full','flags'),('full','joint'),('thermal','mask'),('height','flags'),('profile','mask'),('joint','mask'),('full','raw'),('full','net')]:
        mod=a+'_'+m;ref=c if c in ['raw','net'] else c+'_'+m
        delta=score(mod)-score(ref)
        bd=br(mod)-br(ref)
        bb=np.bincount(t,weights=bd)[days].sum(1)/size
        fix=new[(new.run==run)&(new.year==yr)&(new.scope=='all')].set_index('model')
        results.append([run,yr,mod,ref,fix.loc[mod,'within_RMSE_pp']-fix.loc[ref,'within_RMSE_pp'],*np.quantile(delta,[.025,.975]),bd.mean(),*np.quantile(bb,[.025,.975])])
 for label,mask in [('all',b.z.notna()),('day',b.night==0),('night',b.night==1),('no_top',b.cth.isna()),('top_only',b.cth.notna()&b.basegap.isna()),('both',b.basegap.notna()),('overlap',b.overlap>=.5),('away',b.overlap<.5),('inversion',b.inv>=1)]:
    z=b[mask]
    strata.append([run,yr,label,len(z),int(z.fog.sum()),z.fog.mean(),z.contrast.mean(),z.inv.mean(),*[br(k)[mask].mean() for k in ['mask_split','full_split','mask_moe','full_moe']]])
pd.DataFrame(results,columns='run year model ref delta_within low_within high_within delta_brier low_brier high_brier'.split()).to_csv('ir_delta.csv',index=False,float_format='%.8f')
pd.DataFrame(strata,columns='run year subset n fog rate mean_contrast mean_inv mask_split_Brier full_split_Brier mask_moe_Brier full_moe_Brier'.split()).to_csv('ir_strata.csv',index=False,float_format='%.7f')
for field in ['ACHAC','CMIPC','skin','temperature']:
 m=pd.read_csv('ir_manifest.csv')
 v=m[m.field==field]
 assert len(v)==189 and v.slot.is_unique
 v.to_csv('ir_'+field+'_sources.csv',index=False)
