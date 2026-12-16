import pandas as pd
import numpy as np
r=pd.read_csv('joint/results.csv')
d=pd.read_csv('direct/results.csv')
names={'pooled':'strong_penalty','even_odd':'strong_even','odd_even':'strong_odd','source':'strong_source','weak':'primary'}
for (name,region),a in r.groupby(['scenario','region']):
    b=d[(d.scenario==names[name])&(d.region==region)].iloc[0]
    c=a[(a.ref=='base')&(a.model=='base_flora')].iloc[0]
    assert (a.n==b.n).all() and (a.recorded==b.recorded).all()
    assert np.allclose([c.loss0,c.loss1],[b.loss_base,b.loss_species],atol=2e-5)
    assert np.allclose([c.auc0,c.auc1],[b.auc_base,b.auc_species],atol=1e-4)
    assert len(a)==17
    assert a.improved.between(0,a.blocks).all()
    for k in a.model.unique():
        assert a.loc[a.model==k,'loss1'].nunique()==1
print('All ten cohorts reproduce the direct baseline and flora models.')
