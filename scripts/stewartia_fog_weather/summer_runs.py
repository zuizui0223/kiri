from summer_obs import *
from pyproj import Transformer
def run():
 f=np.load('summer_obs.npz')
 rows=[];pairs=[]
 for key in f.files:
    s,y=key.split('_');a=f[key]
    if not len(a):continue
    assert (np.diff(a[:,0])>0).all()
    t,mo,hh,p,prior,fg,vpd,vis=a.T
    for limit in [0,24,48,72]:
        ok=(p==0)&(prior>=limit)
        mask=ok&(fg==1)
        ix=t[mask]
        lengths=np.diff(np.r_[0,np.where(np.diff(ix)>1)[0]+1,len(ix)]) if ix.size else np.array([])
        day=(hh>=6)&(hh<18)
        rows.append([s,y,limit,len(a),ok.sum(),len(ix),len(lengths),sum(lengths>=3),lengths[lengths>=3].sum(),lengths.max(initial=0),sum(ok&day),sum(mask&day)])
        for k in np.where(mask&np.isfinite(vpd))[0]:
            controls=ok&(fg==0)&(vis>=1000)&(mo==mo[k])&(hh==hh[k])&np.isfinite(vpd)
            if controls.sum()>=3:
                pairs.append([s,y,limit,int(day[k]),vpd[k],vpd[controls].mean(),vpd[controls].mean()-vpd[k]])
 with open('summer_counts.csv','w') as file:
    w=csv.writer(file);w.writerow('station year preceding valid eligible fog runs runs3 hours3 max_run day_hours day_fog'.split());w.writerows(rows)
 tr=Transformer.from_crs(4326,6933,always_xy=True)
 with open('summer_vpd.csv','w') as file:
    w=csv.writer(file);w.writerow('previous phase stations blocks matched vpd_fog vpd_control difference lo hi median_difference'.split())
    for limit in [0,24,48,72]:
        for phase in [-1,0,1]:
            b=defaultdict(list)
            for s,y,l,d,*v in pairs:
                if l==limit and phase in [-1,d]:b[s].append(v)
            G=np.unique(np.floor(np.array([tr.transform(*R[s][:2]) for s in b])/150000),axis=0,return_inverse=True)[1].ravel()
            vals=np.array([np.mean(v,0) for v in b.values()])
            z=np.array([[sum(G==j),sum(vals[G==j,2])] for j in set(G)])
            r=z[np.random.default_rng(231).integers(len(z),size=(4999,len(z)))].sum(1)
            w.writerow([limit,phase,len(b),len(z),sum(map(len,b.values())),*np.round([*vals.mean(0),*np.percentile(r[:,1]/r[:,0],[2.5,97.5]),np.median(vals[:,2])],5)])
if __name__=='__main__':run()
