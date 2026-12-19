"""Spatial validation of shallow-cloud and capping inversion frequencies."""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
out=Path('cap_results')
out.mkdir(exist_ok=True)
s=pd.read_csv('ranges.csv',dtype={'key':str}).set_index('key')
def props(h,c,z):
    # Height above the station to first downward crossing of 10% cloud.
    assert h[0]<z and h[-1]>z+500
    g=np.interp(z,h,c)
    if g<.1:return g,np.nan
    k=(h>z)&(h<z+500)
    x=np.r_[z,h[k],z+500]
    y=np.r_[g,c[k],np.interp(z+500,h,c)]
    js=np.flatnonzero(y<.1)
    if not len(js):return g,np.nan
    j=js[0]
    return g,x[j-1]+(x[j]-x[j-1])*(y[j-1]-.1)/(y[j-1]-y[j])
def inversion(h,t,z,top):
    # Contiguous positive temperature gradients on native layers.
    a=np.diff(t)>0
    starts=np.flatnonzero(a & ~np.r_[False,a[:-1]])
    ends=np.flatnonzero(a & ~np.r_[a[1:],False])+1
    layers=[(abs(h[i]-top),t[j]-t[i],h[j]-h[i]) for i,j in zip(starts,ends)
            if z-100<=h[i]<=z+1500 and t[j]-t[i]>=.2 and h[j]-h[i]>=30]
    return min(layers) if layers else None
def generate():
    files=sorted(Path('profiles').rglob('cap*.npz'))
    assert len(files)==84,len(files)
    for path in files:
        with np.load(path) as data:
            idx={tuple(q):i for i,q in enumerate(data['cols'])}
            obs=data['obs'][:,:,::-1].astype(float)
            met=data['met'][:,::-1].astype(float)
            time=pd.Timestamp(str(data['time']))
        assert time.year not in [2023,2024] and time.hour==9
        for key,r in s.iterrows():
            x=r.x*4
            y=(90+r.y)*4
            row=np.zeros(12)
            for i in [int(y),int(y)+1]:
                for j in [int(x),int(x)+1]:
                    w=(1-abs(i-y))*(1-abs(j-x))
                    if w==0:continue
                    k=idx[i,j]
                    block=obs[:,:,:,k]
                    h,c=block[2]
                    temp,q,u,v=met[:,:,k]
                    cf,tops=np.array([props(H,C,r.z) for H,C in block]).T
                    row[0]+=w*cf[2]
                    row[1]+=w*c[h>r.z+1000].max()
                    height=r.z+200
                    wind=np.array([np.interp(height,h,xv) for xv in [u,v]])
                    speed=np.linalg.norm(wind)
                    flux=np.nan
                    if speed>.1:
                        unit=wind/speed
                        ii=round(y-4*30*unit[1]/111)
                        jj=round(x-4*30*unit[0]/(111*np.cos(np.deg2rad(r.y))))
                        l=idx[ii,jj]
                        hu=obs[2,0,:,l]
                        if hu[0]<=height<=hu[-1]:
                            qu,uu,vu=[np.interp(height,hu,xv) for xv in met[1:,:,l]]
                            flux=1000*qu*max(0,np.dot([uu,vu],unit))
                    if np.isfinite(flux):
                        row[2]+=w*flux
                        row[3]+=w
                    shallow=np.isfinite(tops)
                    if not shallow[2]:continue
                    row[4]+=w
                    duration=1+np.cumprod(shallow[:2][::-1]).sum()+np.cumprod(shallow[3:]).sum()
                    row[5]+=w*duration
                    row[6]+=w*(duration==5)
                    if np.isfinite(flux):row[7]+=w*flux
                    inv=inversion(h,temp,r.z,tops[2])
                    if inv is not None:
                        gap,rise,width=inv
                        row[8]+=w
                        row[9]+=w*np.exp(-gap/250)
                        row[10]+=w*rise
                        row[11]+=w*width
            yield [key,time,*row]
cols='key time C U flux support shallow hours censored wet capped near rise width'.split()
if Path('cap_events.csv.gz').exists():
    d=pd.read_csv('cap_events.csv.gz',dtype={'key':str},parse_dates=['time'])
else:
    d=pd.DataFrame(generate(),columns=cols)
assert len(d)==3024 and not d.duplicated(['key','time']).any()
assert not d.time.dt.year.isin([2023,2024]).any()
d.to_csv(out/'cap_events.csv.gz',index=False)
d['upper']=d.C*(1-d.U)
scores=[];pred=[]
for tag,h,target in [('main',d,'fog'),('early',d[d.time.dt.year<2023],'fog'),('humid',d,'humid')]:
    z=h.groupby('key').mean(numeric_only=True).join(s)
    z['supply']=z.flux/z.support
    z['duration']=z.hours/z.shallow.replace(0,np.nan)
    z['inversion_fraction']=z.capped/z.shallow.replace(0,np.nan)
    z.to_csv(out/(tag+'_sites.csv'))
    base=['z','cif_day','shallow']
    inv=['capped','near','rise','width']
    wind=['supply','wet']
    full=base+inv+['hours']+wind
    models={'MCI':[],'upper':[],'base':base[:2],'shallow':base,'inversion':base+inv,
            'duration':base+['hours'],'wind':base+wind,'full':full,
            'noInv':base+['hours']+wind,'noTime':base+inv+wind,'noWind':base+inv+['hours']}
    num=z.select_dtypes('number')
    c=num-num.groupby(z.area).transform('mean')
    for area,sub in z.groupby('area'):
        k=z.area==area
        y=c.loc[k,target].values
        for name,feat in models.items():
            if feat:
                X=c[feat]/c.loc[~k,feat].std().replace(0,1)
                train=X.loc[~k].values
                coef=np.linalg.solve(train.T@train+4*np.eye(len(feat)),train.T@c.loc[~k,target].values)
                est=X.loc[k].values@coef
            else:
                est=c.loc[k,'upper' if name=='upper' else 'cif_day'].values
            assert np.isfinite(est).all()
            scores.append([tag,area,name,len(y),100*np.sqrt(np.mean((est-y)**2)),spearmanr(y,est).statistic])
            pred.extend(zip([tag]*len(y),[area]*len(y),[name]*len(y),sub.index,y,est))
q=pd.DataFrame(scores,columns='period area model n rmse_pp rho'.split())
q.to_csv(out/'scores.csv',index=False)
pd.DataFrame(pred,columns='period area model key observed predicted'.split()).to_csv(out/'predictions.csv',index=False)
res=pd.concat([f.groupby(['period','model'])[['rmse_pp','rho']].mean().assign(panel=label) for label,f in [('five',q),('external',q[q.area!='Alps'])]])
res.to_csv(out/'summary.csv')
print(res.round(5).to_string())
print(q.query("period=='main' and model in ['MCI','full','shallow']").round(5).to_string(index=False))
print(d[cols[2:]].mean())
