"""Test windward lifting against frozen MCI and a reversed-direction control."""
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from pathlib import Path
s=pd.read_csv('ranges.csv',dtype={'key':str}).set_index('key')
out=Path('uplift_out')
out.mkdir(exist_ok=True)
def extract():
    for batch in ['first','second']:
        files=sorted(Path(batch).rglob('cap*.npz'))
        assert len(files)==84,(batch,len(files))
        for path in files:
            with np.load(path) as f:
                time=pd.Timestamp(str(f['time']))
                idx={tuple(q):i for i,q in enumerate(f['cols'])}
                H=f['obs'][2,0,::-1].astype(float)
                met=f['met'][:,::-1].astype(float)
            for key,r in s.iterrows():
                y=(90+r.y)*4
                x=r.x*4
                # Steering wind at observation elevation plus 200 m
                wind=np.zeros(2)
                for i in [int(y),int(y)+1]:
                    for j in [int(x),int(x)+1]:
                        l=idx[i,j]
                        wind+=(1-abs(i-y))*(1-abs(j-x))*np.array([np.interp(r.z+200,H[:,l],m[:,l]) for m in met[2:]])
                speed=np.linalg.norm(wind)
                for side in [1,-1]:
                    unit=side*wind/max(speed,1e-8)
                    i=round(y-30*unit[1]*4/111)
                    j=round(x-30*unit[0]*4/(111*np.cos(np.deg2rad(r.y))))
                    l=idx[i,j]
                    h=H[:,l]
                    t,q,u,v=met[:,:,l]
                    dist=1000*np.hypot((i-y)*111/4,(j-x)*111*np.cos(np.deg2rad(r.y))/4)
                    source=h[0]+100
                    T,Q,U,V=[np.interp(source,h,m) for m in (t,q,u,v)]
                    flow=max(0,np.dot([U,V],side*unit)) if speed>.1 else 0
                    flux=1000*Q*flow
                    p=1013.25*np.exp(-source/8300)
                    loge=np.log(max(1e-8,p*Q/(.622+.378*Q))/6.112)
                    td=243.5*loge/(17.67-loge)
                    lcl=source+125*max(0,T-273.15-td)
                    lift=max(0,r.z-source)
                    slope=lift/max(dist,1000)
                    gap=r.z-lcl
                    reach=float(lift>0 and gap>=0)
                    lapse=(np.interp(source+500,h,t)-T+4.9)/500
                    N=np.sqrt(max(0,9.81*lapse/T))
                    trans=flow/(flow+N*lift+1e-8)
                    # Strongest contiguous inversion intersecting ascent
                    pos=np.diff(t)>0
                    starts=np.flatnonzero(pos & ~np.r_[False,pos[:-1]])
                    ends=np.flatnonzero(pos & ~np.r_[pos[1:],False])+1
                    layers=[(t[b]-t[a],h[a]) for a,b in zip(starts,ends) if h[b]>source and h[a]<r.z and t[b]-t[a]>=.2 and h[b]-h[a]>=30]
                    rise,base=max(layers,default=(0,r.z))
                    block=rise*max(0,r.z-base)/1000
                    yield [batch,time,key,side,dist,source,lcl,gap,slope,flow,flux,reach,N,block,flux*slope,flux*reach,flux*slope*reach,flux*slope*reach*trans,flux*slope*reach*trans/(1+block)]
cols='batch time key side dist source lcl gap slope flow flux reach N block upslope moist cross stable gated'.split()
if Path('uplift_events.csv.gz').exists():
    d=pd.read_csv('uplift_events.csv.gz',dtype={'key':str},parse_dates=['time'])
else:
    d=pd.DataFrame(extract(),columns=cols)
assert len(d)==12096 and not d.duplicated(['key','time','side']).any()
assert not d.time.dt.year.isin([2023,2024]).any() and np.isfinite(d[cols[3:]]).all().all()
d.to_csv(out/'uplift_events.csv.gz',index=False)
scores=[];pred=[];sites=[]
base=['z','cif_day']
models={'MCI':[],'base':base,'source':base+['flux'],'terrain':base+['slope'],'main_effects':base+['flux','slope','reach','N','block'],'slope_flux':base+['upslope'],'moist':base+['moist'],'lift':base+['cross'],'stable':base+['stable'],'gate':base+['gated'],'full':base+['flux','slope','reach','N','block','upslope','moist','cross','stable','gated']}
for period,frame,target in [('all',d,'fog'),('early',d[d.time.dt.year<2023],'fog'),('first',d[d.batch=='first'],'fog'),('second',d[d.batch=='second'],'fog'),('humid',d,'humid')]:
    for side,t in frame.groupby('side'):
        z=t.groupby('key').mean(numeric_only=True).join(s)
        if period=='all':sites.append(z)
        num=z.select_dtypes('number')
        c=num-num.groupby(z.area).transform('mean')
        for area,sub in z.groupby('area'):
            k=z.area==area
            y=c.loc[k,target].values
            for name,features in models.items():
                if features:
                    X=c[features]/c.loc[~k,features].std().replace(0,1)
                    tr=X.loc[~k].values
                    coef=np.linalg.solve(tr.T@tr+4*np.eye(len(features)),tr.T@c.loc[~k,target].values)
                    est=X.loc[k].values@coef
                else:est=c.loc[k,'cif_day'].values
                scores.append([period,side,area,name,len(y),100*np.sqrt(np.mean((est-y)**2)),spearmanr(y,est).statistic])
                pred.extend(zip([period]*len(y),[side]*len(y),[area]*len(y),[name]*len(y),sub.index,y,est))
pd.concat(sites).to_csv(out/'sites.csv')
p=pd.DataFrame(pred,columns='period side area model key observed predicted'.split())
p.to_csv(out/'pred.csv',index=False)
a=pd.DataFrame(scores,columns='period side area model n rmse rho'.split())
a.to_csv(out/'scores.csv',index=False)
b=a.groupby(['period','side','model'])[['rmse','rho']].mean()
b.to_csv(out/'summary.csv')
print(b.loc['all'].round(5).to_string())
print(b.loc['early'].round(5).to_string())
print(d.groupby('side')[['dist','flux','slope','reach','block']].mean())
