"""Restricted daylight build and map-space validation of RealFog Japan 1.2."""
import numpy as np,pandas as pd,rasterio as rio,shutil,hashlib
from pathlib import Path
import cloudline as c, realfog11 as m
from scipy.special import expit
out=Path('rc12')
out.mkdir(exist_ok=True)
root=next(Path('v11').rglob('*_fog_by_hour_may-oct.tif')).parent
def src(k):return root/f'RealFog_Japan_v1.1_{k}.tif'
def dest(k):return out/f'RealFog_Japan_v1.2-rc1_{k}.tif'
with rio.open(src('flag')) as f:
    T=f.transform
    mask=f.read(1)>0
    shape=mask.shape
i,j=np.nonzero(mask)
assert len(i)==344609
la=T.f+T.e*(i+.5)
lon=T.c+T.a*(j+.5)
G=pd.read_pickle(c.G1('land/**/jp.pkl'))
z=np.full(shape,np.nan,np.float32)
z[G.i.astype(int),G.j.astype(int)]=G.z
z=z[i,j].astype(float)
assert np.isfinite(z).all()
def read(k):
    with rio.open(src(k)) as f:
        assert f.transform==T and f.shape==shape
        q=[]
        for a in range(f.count):
            b=f.read(a+1)
            assert np.array_equal(b!=65535,mask)
            q.append(b[i,j])
        return np.array(q)*1e-4
def write(k,data,labels=None):
    assert np.isfinite(data).all() and data.min()>=0 and data.max()<=1
    with rio.open(src('fog' if labels else k)) as f:
        prof=f.profile.copy()
        desc=labels or f.descriptions
    prof.update(count=len(data),compress='deflate',predictor=2)
    with rio.open(dest(k),'w',**prof) as f:
        f.scales=[1e-4]*len(data)
        f.update_tags(status='research candidate',basis='RealFog Japan 1.1 and camera estimates')
        a=np.full(shape,65535,np.uint16)
        for b,row in enumerate(data):
            a[i,j]=np.rint(row*10000).astype(np.uint16)
            f.write(a,b+1)
            if desc[b]:f.set_band_description(b+1,desc[b])
    with rio.open(dest(k)) as f:
        for b,row in enumerate(data):
            a=f.read(b+1)
            assert np.array_equal(a!=65535,mask) and np.array_equal(a[i,j],np.rint(row*10000))
cams={60:'Yakushima',58:'Aso',59:'Kirishima',101:'Kuju',68:'Karasugasen',100:'Daisenji',99:'Hiruzen',93:'Hotaka'}
D=pd.read_pickle('r14/ten.pkl')
D=D[D.cam.isin(cams)&D.t0.dt.hour.isin([9,12,15])].copy()
D['year']=D.t0.dt.year
D['warm']=D.t0.dt.month.between(5,10)
D['hr']=D.t0.dt.hour
assert set(D.cam)==set(cams)
dist={}
for n in cams:
    a,d,R=c.VIEW[n]
    y,x=c.POS[n]
    x+=d*np.sin(np.deg2rad(a))/(111320*np.cos(np.deg2rad(y)))
    y+=d*np.cos(np.deg2rad(a))/111200
    dist[n]=np.hypot(111.2*(la-y),111.32*np.cos(np.deg2rad(y))*(lon-x))
seasons=['may-oct','nov-apr']
hour=[read('fog_by_hour_'+s) for s in seasons]
def weights(n,h):
    ix=np.flatnonzero(dist[n]<=c.VIEW[n][2]/1000)
    w=np.exp(-.5*((z[ix]-h)/50)**2)
    assert w.sum()>0
    return ix,w/w.sum()
# Learn shifts on maps, not the model's resampled weather at photo times.
means=[]
for (n,w,hr,h),q in D.groupby(['cam','warm','hr','h']):
    ix,v=weights(n,h)
    means.append((n,w,hr,h,hour[int(not w)][hr//3,ix]@v))
D=D.drop(columns='v11').merge(pd.DataFrame(means,columns=['cam','warm','hr','h','v11']),on=['cam','warm','hr','h'],validate='m:1')
def fit(d):
    return {n:m.fit(g) for n,g in d.groupby('cam') if g.year.nunique()>=1}
def correction(F,w,ix):
    den=np.zeros(len(ix))
    shift=np.zeros((3,len(ix)))
    for n,f in F.items():
        if w not in f['warm']:continue
        low,high=f['r']
        allowed=(z[ix]>=low-25)&(z[ix]<high+25)
        a=m.near(dist[n][ix])*allowed
        den+=a
        for l,hr in enumerate([9,12,15]):
            shift[l]+=a*m.delta(f['p'],w,hr,np.clip(z[ix],low,high),f['mid'])
    return shift/np.maximum(1,den),np.minimum(1,den)
def adjust(p,d):
    return np.where(d==0,p,expit(m.lo(p)+d))
def evaluate(n,test,F,mode,fold):
    site=cams[n]
    for w,g in test.groupby('warm'):
        base=hour[int(not w)]
        pred=[]
        for (h,hr),q in g.groupby(['h','hr']):
            ix,v=weights(n,h)
            shift,support=correction(F,w,ix)
            a=base[hr//3,ix]
            b=np.round(adjust(a,shift[hr//3-3]),4)
            pred.append((site,mode,fold,w,h,hr,len(q),q.seen.mean(),a@v,b@v,support@v))
        rows.extend(pred)
rows=[]
for yr in sorted(D.year.unique()):
    F=fit(D[D.year!=yr])
    for n,g in D[D.year==yr].groupby('cam'):
        evaluate(n,g,F,'year',yr)
F=fit(D)
for n,g in D.groupby('cam'):
    evaluate(n,g,{k:f for k,f in F.items() if k!=n},'camera',0)
V=pd.DataFrame(rows,columns=['site','mode','year','warm','h','hr','n','seen','base','rc','weight'])
V.to_csv(out/'validation.csv',index=False)
metrics=[]
for (site,mode),g in V.groupby(['site','mode']):
    a=g.groupby(['year','warm','hr','h'])[['seen','base','rc','weight']].mean()
    metrics.append(dict(site=site,mode=mode,support=a.weight.mean(),**{k:100*(a[k]-a.seen).abs().mean() for k in ['base','rc']}))
B=pd.DataFrame(metrics)
B.to_csv(out/'scores.csv',index=False)
print('RESULT',B.to_string(index=False),flush=True)
monthly=read('fog_by_month')
dry=read('fog_without_rain_by_month')
totals=read('fog')
dtot=read('fog_without_rain')
def update_dry(orig,new,old):
    return np.minimum(new,np.round(orig*np.divide(new,old,out=np.ones_like(old),where=old>0),4))
support=[]
audit=[]
for b,s in enumerate(seasons):
    suffix='_by_hour_'+s
    old=hour[b]
    updated=old.copy()
    shift,w=correction(F,b==0,np.arange(len(i)))
    support.append(w)
    updated[3:6]=np.round(adjust(old[3:6],shift),4)
    assert np.array_equal(updated[[0,1,2,6,7]],old[[0,1,2,6,7]])
    assert np.allclose(updated[:,w==0],old[:,w==0])
    olddry=read('fog_without_rain'+suffix)
    dryhour=update_dry(olddry,updated,old)
    assert np.all(dryhour<=updated)
    write('fog'+suffix,updated)
    write('fog_without_rain'+suffix,dryhour)
    idx=np.flatnonzero(w>0)
    mm=np.array([4,5,6,7,8,9] if b==0 else [0,1,2,3,10,11])
    key=np.ix_(mm,idx)
    orig=monthly[key].copy()
    target=np.clip(orig.mean(0)+(updated[:,idx]-old[:,idx]).mean(0),0,1)
    lower=np.full(len(idx),-40.)
    upper=-lower
    for _ in range(50):
        mid=(lower+upper)/2
        small=expit(m.lo(orig)+mid).mean(0)<target
        lower=np.where(small,mid,lower)
        upper=np.where(small,upper,mid)
    monthly[key]=np.round(expit(m.lo(orig)+mid),4)
    dry[key]=update_dry(dry[key],monthly[key],orig)
    totals[b,idx]=np.round(monthly[key].mean(0),4)
    dtot[b,idx]=np.round(dry[key].mean(0),4)
    audit.append(dict(season=s,support=len(idx),changed=int(np.any(abs(updated-old)>1e-6,0).sum()),max_change_pp=100*abs(updated-old).max(),delta_error_pp=100*abs(monthly[key].mean(0)-target).max(),dry_unmodified_excess=int((olddry>old).sum())))
    print('DATA',audit[-1],flush=True)
idx=np.flatnonzero(np.max(support,axis=0)>0)
for v,u in [(totals,monthly),(dtot,dry)]:
    v[2,idx]=np.round(u[:,idx].mean(0),4)
    assert abs(v[2]-u.mean(0)).max()<.00016
for k,v,d in [('fog',totals,dtot),('fog_by_month',monthly,dry)]:
    write(k,v)
    write(k.replace('fog','fog_without_rain'),np.minimum(v,d))
write('photo_weight',np.array(support),['May-Oct','Nov-Apr'])
for name in ['flag','fog_without_level']:shutil.copy(src(name),dest(name))
for f in root.glob('*ATTRIBUTION*'):shutil.copy(f,out)
pd.DataFrame(audit).to_csv(out/'audit.csv',index=False)
shutil.copy('docs/rf12rc1/PLAN.md',out/'README.md')
(out/'SHA256SUMS').write_text(''.join(hashlib.sha256(p.read_bytes()).hexdigest()+'  '+p.name+'\n' for p in sorted(out.iterdir()) if p.is_file() and p.name!='SHA256SUMS'))
