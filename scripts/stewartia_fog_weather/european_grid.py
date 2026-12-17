from terrain_project import center,geom,mesh
from international import *
from climate_project import grid
from pathlib import Path
import json
from scipy.stats import rankdata
from collections import defaultdict
train=load('foreign')
n,k=np.vstack([a[:,:2] for a in train.values()]).T
x=np.vstack([X[s] for s in train])
def fit_et(a):
    return ExtraTreesRegressor(n_estimators=120,min_samples_leaf=10,random_state=101,n_jobs=1).fit(a,k/n,sample_weight=n)
full=fit_et(x)
relief=fit_et(x[:,:8])
days=np.tile([31,28,31,30,31,30,31,31,30,31,30,31],2)
def build_batch(g,h):
    z=np.array([a[0] for a in g]);far=np.array([a[1] for a in g]);sky=np.array([a[2] for a in g])
    t,d,w,c,theta=[np.asarray(h[f],float) for f in ['temperature_2m','dew_point_2m','wind_speed_10m','cloud_cover_low','wind_direction_10m']]
    j=((theta+5)//10).astype(int)%36
    w=w/3.6;c=c/100
    dep=(t-d).clip(0);lcl=125*dep
    m=np.array(h['time'],dtype='datetime64[h]')+np.timedelta64(9,'h')
    b=m.astype('datetime64[M]').astype(int)%12+12*((m.astype(int)%24<6)|(m.astype(int)%24>=18))
    v=np.c_[t,dep,w,c,c*(lcl<125),(lcl<125)*(w<2)]
    u=np.array([v[b==i].mean(0) for i in range(24)])
    idx=np.arange(24)
    a=np.empty((len(z),24,16))
    a[:,:,0]=z[:,None]
    a[:,:,1:4]=np.c_[np.sin(idx*np.pi/6),np.cos(idx*np.pi/6),idx//12]
    a[:,:,4:8]=np.c_[z-far.mean(1),far.std(1),sky.mean(1),(sky<.025).mean(1)][:,None,:]
    a[:,:,8:13]=u[:,:5];a[:,:,15]=u[:,5]
    dz=(z[:,None]-far).clip(0)
    shield=np.exp(-sky/.1)
    for i in range(24):
        ix=b==i;sect=j[ix]
        reach=c[ix]/(1+np.exp((lcl[ix]-dz[:,sect])/80))
        a[:,i,13]=reach.mean(1)
        a[:,i,14]=(reach*w[ix]*shield[:,sect]).mean(1)
    assert np.isfinite(a).all()
    return a
def check():
    h=json.load(open('other_wind2016.json'))
    for s in sorted(set(h)&set(S))[:4]:
        a=build_batch([geom(*R[s][:2])],h[s]['hourly'])[0]
        np.testing.assert_allclose(a,X[s],atol=1e-9)
def project():
    check()
    pts=grid();nodes={}
    for start in range(0,len(pts),20):
        block=json.load(open(f'project_era{start:03}.json'))
        nodes.update(dict(zip(pts[start:start+20],block)))
    assert len(nodes)==len(pts)
    G=load('projection_dem')
    for s in S:
        key=mesh(*R[s][:2])
        if key not in G:G[key]=geom(*center(key))
    groups=defaultdict(list)
    for key in G:
        pt=tuple(round(a*2)/2 for a in center(key))
        if pt not in nodes:pt=min(nodes,key=lambda p:(p[0]-pt[0])**2*.67+(p[1]-pt[1])**2)
        groups[pt].append(key)
    out={}
    for i,(pt,keys) in enumerate(groups.items()):
        h=nodes[pt]
        for j in range(0,len(keys),500):
            sub=keys[j:j+500]
            a=build_batch([G[key] for key in sub],h['hourly']).reshape(-1,16)
            scores=[np.average(tree.predict(a[:,:end]).clip(1e-6,1-1e-6).reshape(-1,24),weights=days,axis=1) for tree,end in [(full,16),(relief,8)]]
            for key,p,r in zip(sub,*scores):
                lon,lat=center(key)
                distance=111*np.hypot((lon-h['longitude'])*np.cos(np.deg2rad(lat)),lat-h['latitude'])
                out[key]=(p,r,G[key][0],distance)
        if i%25==0:print(i,len(out),flush=True)
    pickle.dump(out,open('eu_projection.pkl','wb'))
    verify(out)
def verify(out):
    years=[load(f'y{y}') for y in [2018,2020,2021,2022]]
    with open('grid_check.csv','w') as f:
        w=csv.writer(f);w.writerow('group sites model rho avg_km max_km'.split())
        for label,ids in [('all',S),('high',target),('low',sorted(set(S)-set(target)))]:
            vals=np.array([out[mesh(*R[s][:2])] for s in ids])
            obs=[np.mean([b[s][:,1].sum()/b[s][:,0].sum() for b in years if s in b]) for s in ids]
            for j,name in enumerate(['full','terrain','height']):
                w.writerow([label,len(ids),name,spearmanr(obs,vals[:,j]).statistic,vals[:,3].mean(),vals[:,3].max()])
if __name__=='__main__':project()
