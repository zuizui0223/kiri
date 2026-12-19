"""Repeat calendar and paired, month-matched thinning controls."""
import pandas as pd,numpy as np
from pathlib import Path
from scipy.stats import rankdata
out=Path('density')
out.mkdir(exist_ok=True)
s=pd.read_csv('ranges.csv',dtype={'key':str}).set_index('key').sort_index()
def read(folder):
    d=pd.read_csv(folder+'/cap_events.csv.gz',dtype={'key':str},parse_dates=['time'])
    assert len(d)==3024 and not d.time.dt.year.isin([2023,2024]).any()
    d['month']=d.time.dt.to_period('M')
    d['upper']=d.C*(1-d.U)
    return d.set_index(['month','key']).sort_index()
a,b=read('first'),read('cap_results')
assert a.index.is_unique and a.index.equals(b.index) and (abs(a.time-b.time)==pd.Timedelta(days=14)).all()
pd.concat([a,b]).reset_index().to_csv(out/'events.csv.gz',index=False)
rng=np.random.default_rng(20261220)
cols=['shallow','capped','near','rise','width','hours','flux','support','wet','upper']
models={'MCI':[],'upper':[],'base':['z','cif_day']}
base=models['base']+['shallow']
inv=['capped','near','rise','width']
wind=['supply','wet']
models.update(shallow=base,inversion=base+inv,duration=base+['hours'],wind=base+wind,full=base+inv+['hours']+wind)
scores=[];stab=[];controls=[]
for period in ['main','early','humid']:
    sel=(a.time.dt.year<2023) if period=='early' else np.ones(len(a),bool)
    A,B=[f.loc[sel,cols].values.reshape(-1,len(s),len(cols)) for f in [a,b]]
    assert A.shape[0]==(72 if period=='early' else 84)
    # One choice per month shared across all stations.
    mask=rng.integers(0,2,(500,A.shape[0]))
    sim=A.mean(0)+np.einsum('bt,tnp->bnp',mask,B-A)/A.shape[0]
    v=np.concatenate([np.stack([A.mean(0),B.mean(0),(A.mean(0)+B.mean(0))/2]),sim])
    data={k:v[:,:,j] for j,k in enumerate(cols)}
    data['supply']=data['flux']/data['support']
    data['duration_ratio']=data['hours']/np.where(data['shallow']>0,data['shallow'],np.nan)
    for f in ['z','cif_day','fog','humid']:data[f]=np.broadcast_to(s[f].values,v.shape[:2])
    if period=='main':
        pd.DataFrame({k:x[2] for k,x in data.items()},index=s.index).join(s.area).to_csv(out/'sites.csv')
    cen={k:x.copy() for k,x in data.items()}
    for region in s.area.unique():
        k=(s.area==region).values
        for name,x in data.items():
            cen[name][:,k]-=x[:,k].mean(axis=1,keepdims=True)
            if period=='main' and name not in ['z','cif_day','fog','humid','flux','support']:
                u=x[:2,k]
                valid=np.isfinite(u).all(axis=0)
                r=rankdata(u[:,valid],axis=1)
                rho=np.corrcoef(r)[0,1] if r.shape[1]>2 and min(r.std(1))>0 else np.nan
                stab.append([region,name,valid.sum(),rho])
    for model,features in models.items():
        diagnostics=[]
        for region in s.area.unique():
            k=(s.area==region).values
            y=cen['humid' if period=='humid' else 'fog'][0,k]
            if features:
                X=np.stack([cen[f] for f in features],axis=-1)
                scale=X[:,~k].std(axis=1,ddof=1,keepdims=True)
                X=X/np.where(scale>0,scale,1)
                tr=X[:,~k]
                tt=tr.transpose(0,2,1)
                rhs=tt@cen['humid' if period=='humid' else 'fog'][0,~k,None]
                beta=np.linalg.solve(tt@tr+4*np.eye(len(features)),rhs)
                pred=(X[:,k]@beta)[:,:,0]
            else:pred=cen['cif_day' if model=='MCI' else 'upper'][:,k]
            rmse=100*np.sqrt(((pred-y)**2).mean(1))
            ranks=rankdata(pred,axis=1)
            obs=rankdata(y)
            rho=((ranks-ranks.mean(1,keepdims=True))*(obs-obs.mean())).mean(1)/(ranks.std(1)*obs.std())
            diagnostics.append(np.c_[rmse,rho])
            for j,tag in enumerate(['first','second','double']):
                scores.append([period,tag,region,model,rmse[j],rho[j]])
        z=np.mean(diagnostics,axis=0)
        controls.append([period,model,*z[2],*np.median(z[3:],axis=0),np.mean(z[2,0]<z[3:,0]),np.mean(z[2,1]>z[3:,1]+1e-9),np.mean((z[2,0]<z[3:,0])&(z[2,1]>z[3:,1]+1e-9))])
q=pd.DataFrame(scores,columns='period calendar area model rmse_pp rho'.split())
q.to_csv(out/'scores.csv',index=False)
t=q.groupby(['period','calendar','model'])[['rmse_pp','rho']].mean()
t.to_csv(out/'summary.csv')
ref=pd.read_csv('first/summary.csv').query("panel=='five'").set_index(['period','model'])
for (period,model),row in t.xs('first',level='calendar').iterrows():
    assert np.allclose(row.values,ref.loc[(period,model),['rmse_pp','rho']].values.astype(float))
st=pd.DataFrame(stab,columns='area feature n rho'.split())
st.to_csv(out/'stability.csv',index=False)
ct=pd.DataFrame(controls,columns='period model rmse rho median_rmse median_rho fraction_rmse_improved fraction_rank_improved fraction_both'.split())
ct.to_csv(out/'controls.csv',index=False)
print(t.round(4).to_string())
print(ct[ct.period=='main'].round(4).to_string(index=False))
print(st.groupby('feature').rho.mean())
