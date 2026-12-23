"""Cross-fitted S2 contrasts in fixed groups of 25 pixels."""
import sys
import numpy as np
import pandas as pd
from pathlib import Path

def groups(a):
    return a.reshape(-1,10,5,10,5).transpose(0,1,3,2,4).reshape(-1,25).astype(float)

def features(p,t):
    for k in ['x','y']: np.testing.assert_array_equal(p[k],t[k])
    z=t['z'].astype(float)
    y,x=np.gradient(z,20,axis=(1,2))
    z,x,y=[groups(a[:,1:-1,1:-1]) for a in [z,x,y]]
    slope=np.arctan(np.hypot(x,y))
    # downhill east/north aspects, weighted by sin(slope)
    east=-x/np.sqrt(1+x*x+y*y)
    north=y/np.sqrt(1+x*x+y*y)
    w=t['wc'].reshape(-1,50,2,50,2).transpose(0,1,3,2,4).reshape(-1,50,50,4)
    wc=np.stack([groups(w[...,i]) for i in range(4)],2)
    classes=[10,20,30,40,50,60,70,80,90,95,100]
    valid=np.isin(wc,classes).all((1,2)) & np.isfinite(z+x+y).all(1)
    same=(wc==wc[:,0:1,0:1]).all((1,2)) & (wc[:,0,0]!=80)
    controls=[z/1000,(z/1000)**2,slope,slope*slope,east,north,east*north,east**2-north**2]
    for k in classes[1:]:
        controls.append((wc==k).mean(2))
    a,b=map(groups,p['snow'])
    clear=np.max(a+b,axis=1)==0
    def snow(s): return [s/10,np.sqrt(s/10),(s>0)*1.]
    allc=controls+snow(a)+snow(b)
    for mode,sel,ctrl,target in [
        ('raw',valid,[],'f'),('terrain_cover',valid,controls,'f'),
        ('early_snow',valid,controls+snow(a),'f'),
        ('both_snow',valid,allc,'f'),
        ('summer',valid,allc,'summer'),
        ('uniform_no_snow',valid&same&clear,controls,'f'),
        ('forest_no_snow',valid&same&clear&(wc[:,0,0]==10),controls,'f')]:
        A=np.stack([v[sel] for v in [*ctrl,*map(groups,p[target])]],2)
        if len(A):
            A-=A.mean(1,keepdims=True)
        B=A.reshape(-1,A.shape[-1])
        yield mode,len(A),B.T@B

def fit(train,test):
    k=len(train)-2
    P=np.vstack([-np.linalg.pinv(train[:k,:k],rcond=1e-8)@train[:k,k:],np.eye(2)]) if k else np.eye(2)
    a=P.T@train@P
    b=P.T@test@P
    beta=a[0,1]/a[0,0]
    u,v,c=b[0,0],b[1,1],b[0,1]
    return [u,v,c,2*beta*c-beta**2*u,beta,test[-1,-1]]

def summary(D,loc,reps=5000):
    pos=loc.to_numpy()
    dist=np.linalg.norm(pos[:,None]-pos[None,:],axis=2)
    block=np.unique(np.floor(pos/300),axis=0,return_inverse=True)[1].ravel()
    n=block.max()+1
    w=np.random.default_rng(20261223).multinomial(n,np.full(n,1/n),size=reps)
    rows=[]; folds=[]
    for mode in next(iter(D.values())):
        M=np.stack([D[t][mode][1] for t in loc.index])
        counts=np.array([D[t][mode][0] for t in loc.index])
        stats=[]
        for b in range(n):
            test=block==b
            train=dist[test].min(0)>250
            assert train.sum()>10 and not (test&train).any()
            s=fit(M[train].sum(0),M[test].sum(0))
            stats.append(s)
            folds.append([mode,b,counts[test].sum(),*s])
        S=np.array(stats)
        def metrics(A):
            u,v,c,g,_,total=A.T
            return np.array([c/np.sqrt(u*v),g/v,g/total])
        r,g,h=metrics(S.sum(0))
        lo,hi=np.nanquantile(metrics(w@S),[.025,.975],axis=1)
        rows.append([mode,counts.sum(),r,lo[0],hi[0],g,lo[1],hi[1],h,int((S[:,3]>0).sum()),int((S[:,1]>0).sum())])
    return pd.DataFrame(rows,columns='model groups r r_lo r_hi gain gain_lo gain_hi gain_vs_raw positive_blocks blocks'.split()),pd.DataFrame(folds,columns='model block groups u v c reduction beta baseline'.split())

def main():
    from pyproj import Transformer
    D={}; loc=[]; count=0
    for file in sorted(Path('out').glob('*.csv.gz')):
        tile=file.name[:5]
        with np.load(f'inputs/{tile}_p.npz') as p,np.load(f'inputs/{tile}_t.npz') as t:
            x,y=p['x'],p['y']
            count+=len(x)
            proj=Transformer.from_crs(32600+int(tile[:2]),6933,always_xy=True)
            ex,ny=proj.transform(x.mean()+500,y.mean()-500)
            loc.append((tile,ex/1000,ny/1000))
            D[tile]={k:(n,m) for k,n,m in features(p,t)}
            print(tile,len(x),D[tile]['raw'][0],flush=True)
    assert count==22032 and len(D)==95
    r,f=summary(D,pd.DataFrame(loc,columns=['tile','x','y']).set_index('tile'))
    assert r.iloc[0].blocks==22
    print(r.to_string(index=False))
    q=Path('controls');q.mkdir(exist_ok=True)
    r.to_csv(q/'summary.csv',index=False)
    f.to_csv(q/'blocks.csv',index=False)
    pd.DataFrame({t:{k:n for k,(n,_) in d.items()} for t,d in D.items()}).T.to_csv(q/'coverage.csv')
    (q/'README.md').write_text(Path('docs/S2_CONTROL.md').read_text()+'\n\n'+r.round(6).to_markdown(index=False)+'\n')
if __name__=='__main__': main()
