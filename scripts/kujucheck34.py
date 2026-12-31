"""Recalculate Kuju scores directly from predictions and joint holdouts."""
from pathlib import Path
import pandas as pd
import numpy as np
root=Path('fusion34')
def read(name):
    return pd.read_csv(root/(name+'.csv'))
p=read('predictions')
q=read('pairs')
s=read('scores')
a=read('audit')
assert a.groupby('method').cells.sum().eq(36833).all()
assert a.groupby('method').size().eq(24).all() and a.band_drift.max()<1e-10
assert np.allclose(q.pred,q.left-q.right) and np.allclose(q.obs,q.obs_left-q.obs_right)
assert p.groupby(['year','cell']).obs.nunique().max()==1
assert q.groupby(['year','a','b']).obs.nunique().max()==1
assert len(q)==4*4*511 and len(p)==4*4*109
q['correct']=np.where(q.obs.abs()<1e-10,np.nan,np.where(q.pred.abs()<1e-10,.5,(q.obs*q.pred>0).astype(float)))
assert np.allclose(q.hit,q.correct,equal_nan=True)
for r in s[s.scope=='all'].itertuples():
    t=p[(p.year==r.year)&(p.method==r.method)]
    f=q[(q.year==r.year)&(q.method==r.method)]
    assert abs(100*(t.obs-t.pred).abs().mean()-r.mae_pp)<1e-10
    assert abs(f.correct.mean()-r.rank)<1e-10
z=s[s.scope=='all'].pivot(index='year',columns='method',values=['mae_pp','rank'])
d=pd.DataFrame(index=z.index)
for method in ['fusion','wind','soft']:
    d[method+'_mae_change_pp']=z['mae_pp'][method]-z['mae_pp']['v11']
    d[method+'_rank_change_pp']=100*(z['rank'][method]-z['rank']['v11'])
d.to_csv(root/'changes.csv')
print(d.round(5).to_string())
print(a.groupby("method").band_drift.max())

rows=[]
cells=read('cells').set_index('cell')
for (year,method),g in q.groupby(['year','method']):
    for area,mask in [('all',g.dz>=0),('within10',g.dz<=10),('within10_far',(g.dz<=10)&(g.distance>=500)),('noise10',(g.dz<=10)&(g.a.map(cells.cluster)<0)&(g.b.map(cells.cluster)<0))]:
        f=g[mask & g.correct.notna()]
        ids=np.union1d(f.a,f.b)
        t=p[(p.method==method)&(p.year==year)&p.cell.isin(ids)]
        assert len(t)==len(ids)
        rows.append([year,area,method,len(t),len(f),100*(t.obs-t.pred).abs().mean(),100*f.correct.mean(),100*(f.obs-f.pred).abs().mean(),50*((f.left-f.obs_left).abs()+(f.right-f.obs_right).abs()).mean()])
m=pd.DataFrame(rows,columns='year area method cells pairs mae_pp rank_pct gap_pp joint_mae_pp'.split())
m.to_csv(root/'matched.csv',index=False)
print(m.groupby(['area','method'])[['cells','pairs','mae_pp','rank_pct','gap_pp','joint_mae_pp']].mean().round(4))
print(m[(m.area=='within10')&m.method.isin(['v11','fusion'])].round(4))
