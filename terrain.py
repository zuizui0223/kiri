"""Wind-aligned terrain path experiment."""
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from pathlib import Path
s=pd.read_csv('ranges.csv',dtype={'key':str}).set_index('key')
out=Path('terrain_out')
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
                    yield [batch,time,key,side,np.degrees(np.arctan2(-unit[0],-unit[1]))%360,dist,source,lcl,gap,slope,flow,flux,reach,N,block,flux*slope,flux*reach,flux*slope*reach,flux*slope*reach*trans,flux*slope*reach*trans/(1+block)]
cols='batch time key side az dist source lcl gap slope flow flux reach N block upslope moist cross stable gated'.split()
if Path('direction_events.csv.gz').exists():
    d=pd.read_csv('direction_events.csv.gz',dtype={'key':str},parse_dates=['time'])
else:
    d=pd.DataFrame(extract(),columns=cols)
assert len(d)==12096 and not d.duplicated(['key','time','side']).any()
assert not d.time.dt.year.isin([2023,2024]).any() and np.isfinite(d[cols[3:]]).all().all()
d.to_csv(out/'direction_events.csv.gz',index=False)
from scipy.ndimage import gaussian_filter1d
d=d[d.side==1].copy()
f=np.load('rays/transects.npz')
assert np.array_equal(f['keys'],s.index.values)
assert np.array_equal(f['dist'],np.arange(0,30001,30))
H=f['height'].astype(float)
s['dem']=H[:,0,0]
s['error']=abs(s.z-s.dem)
# Profile starts upstream and ends at station. Keep the DEM endpoint independent of reported height.
def terrain(H,sigma):
    a=gaussian_filter1d(H,sigma,axis=2,mode='nearest')[:,:,::-1]
    ascent=np.maximum(np.diff(a,axis=2),0)
    gain=ascent.sum(axis=2)
    final=ascent[:,:1000][:,:,-100:].sum(axis=2)
    # Excess over site and maximum obstruction angle from 300 m to 30 km.
    excess=a[:,:,:-10]-a[:,:,-1:]
    ridge=np.maximum(0,excess.max(axis=2))
    angle=np.maximum(0,(excess/f['dist'][10:][::-1]).max(axis=2))
    net=a[:,:,-1]-a[:,:,0]
    return dict(gain=gain,final=final,ridge=ridge,angle=angle,net=net)
idx=s.index.get_indexer(d.key)
sector=np.rint(d.az/5).astype(int).values%72
for prefix,sigma in [('main',3),('fine',1),('smooth',10)]:
    for k,v in terrain(H,sigma).items():
        for orient,rot in [('up',0),('rev',36),('mean',None)]:
            d[prefix+orient+k]=v[idx,(sector+rot)%72] if rot is not None else v.mean(axis=1)[idx]
d.to_csv(out/'profiles.csv.gz',index=False)
scores=[];sites=[];pred=[]
base=['z','cif_day']
fields=['net','gain','final','ridge','angle']
models={'MCI':[],'base':base,'coarse':base+['slope'],'path':base+fields,
        'ascent':base+['gain','final'],'ridge':base+['ridge','angle'],
        'moisture':base+fields+['flux','wetgain','sheltered'],
        'offset':fields,'offset_gain':['gain','final'],'offset_ridge':['ridge','angle'],
        'relative':base+['net'],'lift_only':base+['wetgain']}
for period,frame,target,prefix in [('all',d,'fog','main'),('early',d[d.time.dt.year<2023],'fog','main'),('first',d[d.batch=='first'],'fog','main'),('second',d[d.batch=='second'],'fog','main'),('humid',d,'humid','main'),('fine',d,'fog','fine'),('smooth',d,'fog','smooth'),('aligned',d[d.key.isin(s.index[s.error<=100])],'fog','main')]:
    for orient in ['up','rev','mean']:
        t=frame.copy()
        for k in fields:t[k]=t[prefix+orient+k]
        t['wetgain']=t.flux*t.gain
        t['sheltered']=t.flux*t.final*t.flow/(t.flow+t.N*t.ridge+1e-8)
        z=t.groupby('key')[fields+['flux','wetgain','sheltered','slope']].mean().join(s)
        if period=='all':sites.append(z.assign(direction=orient))
        num=z.select_dtypes('number')
        c=num-num.groupby(z.area).transform('mean')
        for area,sub in z.groupby('area'):
            if len(sub)<4:continue
            k=z.area==area
            y=c.loc[k,target].values
            for name,features in models.items():
                if features:
                    X=c[features]/c.loc[~k,features].std().replace(0,1)
                    tr=X.loc[~k].values
                    anchor=c.cif_day if name.startswith('offset') else c.cif_day*0
                    coef=np.linalg.solve(tr.T@tr+4*np.eye(len(features)),tr.T@(c[target]-anchor).loc[~k].values)
                    est=X.loc[k].values@coef+anchor.loc[k].values
                else:est=c.loc[k,'cif_day'].values
                scores.append([period,orient,area,name,len(y),100*np.sqrt(np.mean((est-y)**2)),spearmanr(y,est).statistic])
                pred.extend(zip([period]*len(y),[orient]*len(y),[area]*len(y),[name]*len(y),sub.index,y,est))
pd.concat(sites).to_csv(out/'sites.csv')
pd.DataFrame(pred,columns='period direction area model key observed predicted'.split()).to_csv(out/'pred.csv',index=False)
a=pd.DataFrame(scores,columns='period direction area model n rmse rho'.split())
a.to_csv(out/'scores.csv',index=False)
b=a.groupby(['period','direction','model'])[['rmse','rho']].mean()
b.to_csv(out/'summary.csv')
print(b.loc['all'].round(5).to_string())
print(b.reset_index().query("direction=='up' and model in ['MCI','path','moisture']").round(5).to_string())
