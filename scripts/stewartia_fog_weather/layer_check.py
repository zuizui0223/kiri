from layer_fetch import *
import numpy as np
from scipy.stats import spearmanr,rankdata
from pyproj import Transformer
import itertools
def valid(a):
 n,fog,low,wwlow,ww,b,mm,ph=a
 return n>=800 and b>=10 and ww>=100 and wwlow>=.8*low
def obs():
    data={}
    for row in list(csv.reader(open('layer_obs.csv')))[1:]:
        s,y=row[:2]
        a=list(map(int,row[2:]))
        if valid(a):data[s,int(y)]=a
    out=[]
    for s in sites:
        row=[]
        for y in [2018,2022]:
            if s in S:
                n,fog,low=np.load(f'{s}_{y}.npy').sum(0)
            else:n,fog,low=data.get((s,y),[0,0,0])[:3]
            row.extend([n,100*fog/n if n else np.nan,100*low/n if n else np.nan])
        out.append(row)
    return np.array(out)
def mean600(a):
    return (a[:,0]/2+a[:,1:-1].sum(1)+a[:,-1]/2)/12
def rho2(a,b):
    a=rankdata(a,axis=1);b=rankdata(b,axis=1)
    a-=a.mean(1,keepdims=True);b-=b.mean(1,keepdims=True)
    with np.errstate(invalid='ignore',divide='ignore'):
        return (a*b).sum(1)/np.sqrt((a*a).sum(1)*(b*b).sum(1))
def partial(x,y,z):
    mat=np.c_[np.ones(len(z)),rankdata(z)]
    ranks=rankdata(np.c_[x,y],axis=0)
    return np.corrcoef((ranks-mat@np.linalg.lstsq(mat,ranks,rcond=None)[0]).T)[0,1]
def analysis():
    m,d,b=np.load('layer_normals.npy')
    raw=np.load('layer_dense.npy')
    a,l,r=raw.mean(0)
    o=obs()
    x,y,z=np.array([u[:3] for u in sites.values()]).T
    ja=np.array([s in S for s in sites])
    ok=np.isfinite(o[:,[1,4]]).all(1)
    eu=~ja&ok
    den=(o[:,0]>=2400)&(o[:,3]>=2400)
    vals=np.column_stack([z,m[:,0],mean600(m),m[:,-1],mean600(d),b[:,0],a[:,0],mean600(a),a[:,-1],mean600(l),mean600(r),*[mean600(k[0]) for k in raw]])
    names='elevation MCI30 band30 top30 dry30 below30 MCI2 band2 top2 shifted2 relative2 band12 band19'.split()
    with open('layer_sites.csv','w') as f:
        w=csv.writer(f);w.writerow(['id','country','reports18','fog18_pct','low18_pct','reports22','fog22_pct','low22_pct',*names])
        for s,v,u,h in zip(sites,vals,o,ja|eu):
            if h:w.writerow([s,sites[s][3],*[round(t,7) if np.isfinite(t) else '' for t in np.r_[u,v]]])
    tr=Transformer.from_crs(4326,6933,always_xy=True)
    bins=np.floor(np.array(tr.transform(x,y)).T/150000)
    with open('layer_skill.csv','w') as f:
        w=csv.writer(f);w.writerow('panel comparison target n blocks baseline_rho candidate_rho difference lo hi partial_elev'.split())
        for label,mask in [('JP',ja),('JP300',ja&(z>=300)),('Europe',eu),('EU_dense',eu&den),('EU_1000',eu&(z>=1000)),('EU_under1000',eu&(z<1000))]:
            for i,j in [(0,1),(1,2),(1,3),(2,4),(0,6),(6,7),(6,8),(7,9),(7,10),(7,2),(11,12)]:
                for target,t in [('2022',o[:,4]),('2018',o[:,1]),('low22',o[:,5])]:
                    h=mask&np.isfinite(vals[:,[i,j]]).all(1)&np.isfinite(t)
                    if h.sum()<5:continue
                    u,v=vals[h,i],vals[h,j];q=t[h]
                    g=np.unique(bins[h],axis=0,return_inverse=True)[1].ravel();J=g.max()+1
                    ci=[np.nan,np.nan]
                    if J>=5 and target=='2022':
                        draws=np.random.default_rng(1812).integers(J,size=(1999,J))
                        bucket={}
                        for draw in draws:
                            ix=np.repeat(np.arange(len(g)),np.bincount(draw,minlength=J)[g])
                            bucket.setdefault(len(ix),[]).append(ix)
                        delta=[]
                        for rows in bucket.values():
                            ix=np.asarray(rows)
                            delta.extend(rho2(q[ix],v[ix])-rho2(q[ix],u[ix]))
                        ci=np.nanpercentile(delta,[2.5,97.5])
                    a0=spearmanr(u,q).statistic;a1=spearmanr(v,q).statistic
                    w.writerow([label,names[j]+'-vs-'+names[i],target,h.sum(),J,*np.round([a0,a1,a1-a0,*ci,partial(v,q,z[h])],5)])
if __name__=='__main__':analysis()
