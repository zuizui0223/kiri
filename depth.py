"""Ground-connected depth, common observation dates and held-out mountain ranges."""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

root=Path('inputs')
out=Path('depth_results')
out.mkdir(exist_ok=True)
def read(path):
    return pd.read_csv(root/path,dtype={'key':str})

def extract(stations,ev,prefix):
    files=sorted(root.glob(prefix+'-*/prof*.npz'))
    assert len(files)==15
    ev.utc=pd.to_datetime(ev.utc)
    for file in files:
        with np.load(file) as p:
            v=p['val'][:,:2].astype(float)
            idx={tuple(q):i for i,q in enumerate(p['col'])}
            times=pd.to_datetime(p['t'])
        for area,group in stations.groupby('area'):
            keep=times.isin(ev[ev.key.isin(group.key)].utc)
            if not keep.any(): continue
            for t in group.itertuples():
                y=(t.y+90)*4
                x=t.x*4
                vals=np.zeros((sum(keep),5))
                for i in [int(y),int(y)+1]:
                    for j in [int(x),int(x)+1]:
                        w=(1-abs(y-i))*(1-abs(x-j))
                        if not w: continue
                        h,c=v[keep,:,:,idx[i,j]].transpose(1,0,2)
                        h=h[:,::-1]-t.z
                        c=c[:,::-1]
                        assert (np.diff(h)>0).all() and (h[:,0]<0).all()
                        def at(z):
                            return np.array([np.interp(z,H,B) for H,B in zip(h,c)])
                        g=at(0)
                        alive=g>=.10
                        def reaches(z):
                            return alive & (at(z)>=.10) & np.all((h<=0)|(h>=z)|(c>=.10),axis=1)
                        mid=reaches(500)
                        deep=reaches(1500)
                        assert not (deep & ~mid).any()
                        assert not (deep & (h[:,-1]<1500)).any()
                        u=np.where(h>1000,c,0).max(1)
                        vals+=w*np.column_stack([g,u,alive & ~mid,mid & ~deep,deep])
                f=pd.DataFrame(vals,columns=['C','U','shallow','middle','deep'])
                f['key']=t.key
                f['utc']=times[keep]
                f['old']=f.C*(1-f.U)
                yield f

if (root/'depth_events.csv.gz').exists():
    events=read('depth_events.csv.gz')
    events.utc=pd.to_datetime(events.utc)
    sites=read('depth_stations.csv')
else:
    a=read('contact-evaluation/stations.csv').query("area=='Alps' and strict")
    r=read('thermal-evaluation/sites.csv').query("period=='all'")
    sites=pd.concat([a,r])[['key','area','z','cif_day','fog','humid']]
    d=read('long-test/all_events.csv.gz').query("sensor=='S'").copy()
    e=read('thermal-evaluation/events.csv.gz')
    events=pd.concat([*extract(a,d,'longera'),*extract(r,e,'thermera')])
    for raw in [d,e]:
        q=raw.merge(events,on=['key','utc'],validate='many_to_one')
        assert len(q)==len(raw) and np.allclose(q.contact,q.C,atol=1e-6) and np.allclose(q.upper,q.U,atol=1e-6)
assert len(events)==8102 and not events.duplicated(['key','utc']).any()
assert len(sites)==sites.key.nunique()==36
sites.to_csv(out/'depth_stations.csv',index=False)
events.to_csv(out/'depth_events.csv.gz',index=False)
bins=['shallow','middle','deep']
events['total']=events[bins].sum(axis=1)
assert events.total.between(0,1+1e-8).all()
events['month']=events.utc.dt.to_period('M')
scores=[]
pred=[]
for tag,b,target in [('all',events,'fog'),('outside',events[~events.utc.dt.year.isin([2023,2024])],'fog'),('humid',events,'humid')]:
    z=b.groupby(['key','month']).mean(numeric_only=True).groupby('key').mean().join(sites.set_index('key'))
    group=z.groupby('area')
    cols=['z','cif_day','old','total',target]+bins
    centered=z[cols]-group[cols].transform('mean')
    models={'MCI':None,'upper':None,'height':['z'],'base':['z','cif_day'],'any':['z','cif_day','total'],'split':['z','cif_day']+bins}
    models.update({k:['z','cif_day',k] for k in bins})
    for area,sub in group:
        k=z.area==area
        y=centered.loc[k,target].values
        for name,features in models.items():
            if features is None:
                est=centered.loc[k,'cif_day' if name=='MCI' else 'old'].values
            else:
                X=centered[features]/centered.loc[~k,features].std()
                train=X.loc[~k].values
                beta=np.linalg.solve(train.T@train+4*np.eye(len(features)),train.T@centered.loc[~k,target].values)
                est=X.loc[k].values@beta
            scores.append([tag,area,name,len(y),100*np.sqrt(np.mean((est-y)**2)),spearmanr(y,est).statistic])
            pred.extend(zip([tag]*len(y),[area]*len(y),[name]*len(y),sub.index,y,est))
    z.to_csv(out/(tag+'_sites.csv'))
s=pd.DataFrame(scores,columns='period area model n rmse_pp rho'.split())
s.to_csv(out/'scores.csv',index=False)
pd.DataFrame(pred,columns='period area model key observed_deviation predicted_deviation'.split()).to_csv(out/'predictions.csv',index=False)
summary=pd.concat([f.groupby(['period','model'])[['rmse_pp','rho']].mean().assign(panel=label) for label,f in [('five',s),('external',s[s.area!='Alps'])]])
summary.to_csv(out/'summary.csv')
print(summary.round(5).to_string())
