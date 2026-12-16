import numpy as np,pandas as pd
s=pd.read_csv('dryspell/exposure.csv')
m=pd.read_csv('dryspell/models.csv')
R=s.query("scope=='all' and method=='mean' and cutoff==0.5").set_index('panel')
assert (R.n==3799).all() and (m.query("target=='family' and panel!='August_above'").cases==511).all()
assert len(m[m.panel=='August'])>0 and np.isfinite(m[['gain','auc0','auc1','lo','hi']]).all().all()
for key in ['vpd','delta','hours','sustained','peak','diff_hours','diff_sustained','diff_peak']:
    np.testing.assert_allclose(R.loc['August',key],R.loc[['2016','2013','2001'],key].mean())
a=[]
for y in ['2001','2013','2016','2020']:
    t=pd.read_csv('dryspell/time_'+y+'.csv')
    np.testing.assert_allclose([t.vpd.mean(),t.high_hours.sum(),t.replacements.sum(),(t.added-t.lost).sum()],
        [R.loc[y,'vpd'],R.loc[y,'hours'],744*R.loc[y,'supported'],R.loc[y,'diff_hours']],atol=1e-7)
    a.append(t)
t=pd.concat(a)
t.to_csv('dryspell/timing.csv',index=False)
v=t[t.year!=2020].groupby('jst').mean()
print(v.groupby(v.index.to_series().between(9,17))[['high_hours','replacements','reference_high','reference_1','added','lost']].sum())
print('JST peak VPD',v.vpd.idxmax(),'peak matched coverage',v.replacements.idxmax())
print(R[['vpd','delta','hours','sustained','peak','diff_hours','diff_sustained','diff_peak']].round(4))
print(m.query("model=='duration' and target=='family'")[['panel','method','cutoff','width','gain','lo','hi']].round(4))
