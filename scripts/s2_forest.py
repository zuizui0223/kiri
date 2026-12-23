import numpy as np
import pandas as pd
from pathlib import Path
from s2_control import summary,groups

def projections(a,mask):
    # Each input row is a common 1 km square. Weighted SSCP on 20 m area units.
    m=mask.astype(float)
    b=np.where(mask[...,None],a,0.)
    n=len(m)
    def gram(y,w):
        q=(y/np.sqrt(np.maximum(w[...,None],1e-10))).reshape(-1,a.shape[-1])
        return q.T@q
    def grid(k):
        y=b.reshape(n,50//k,k,50//k,k,a.shape[-1]).sum((2,4))
        w=m.reshape(n,50//k,k,50//k,k).sum((2,4))
        return gram(y,w)
    x=np.arange(50)*20
    y=np.arange(4)[:,None]*250
    W=np.maximum(0,np.minimum(y+250,x+20)-np.maximum(y,x))/20
    z=W@b.transpose(0,3,1,2)@W.T
    p=gram(z.transpose(0,2,3,1),W@m@W.T)
    total=grid(50)
    a20,a100,a500=grid(1),grid(5),grid(25)
    return {'500':a500-total,'250':p-total,'100':a100-total,'20':a20-total,
        '250in500':p-a500,'100in500':a100-a500,'20in100':a20-a100}

def features(p,t):
    for k in ['x','y']: np.testing.assert_array_equal(p[k],t[k])
    z=t['z'].astype(float)
    y,x=np.gradient(z,20,axis=(1,2))
    z,x,y=[a[:,1:-1,1:-1] for a in [z,x,y]]
    slope=np.arctan(np.hypot(x,y))
    e=-x/np.sqrt(1+x*x+y*y); h=y/np.sqrt(1+x*x+y*y)
    f=p['f'].astype(float)
    snow=p['snow'].astype(float)
    forest=(t['wc']==10).reshape(-1,10,10,10,10).all((2,4))
    forest &= np.isfinite(groups(z+x+y)).all(1).reshape(-1,10,10)
    clear=forest & (groups(snow.sum(0)).max(1).reshape(-1,10,10)==0)
    controls=[z/1000,(z/1000)**2,slope,slope**2,e,h,e*h,e**2-h**2]
    s=snow[0]
    for panel,mask,c in [('forest',forest,controls+[s/10,np.sqrt(s/10),(s>0)*1.]),('clear',clear,controls)]:
        keep=(mask.sum((1,2))>=50)&(mask.reshape(-1,2,5,2,5).sum((2,4)).min((1,2))>=7)
        a=np.stack([v[keep] for v in [*c,*f]],axis=-1)
        m=mask[keep].repeat(5,1).repeat(5,2)
        stats=projections(a,m)
        for k,v in stats.items():
            yield panel+'_'+k,int(keep.sum()),v,int(m.sum()//25)
        if panel=='clear':
            # Replay the original within-100 m forest subset without the 1 km filter.
            g=clear.ravel()
            b=np.stack([groups(v)[g] for v in [*c,*f]],axis=2)
            b-=b.mean(axis=1,keepdims=True)
            b=b.reshape(-1,b.shape[-1])
            yield 'replay',int(g.sum()),b.T@b,int(g.sum())

def common(f):
    rng=np.random.default_rng(20261223)
    n=f.block.nunique()
    w=rng.multinomial(n,np.full(n,1/n),size=5000)
    rows=[]
    for panel in ['forest','clear']:
        def v(key,col='reduction'):
            return f[f.model==panel+'_'+key].sort_values('block')[col].values
        den=v('500','v')+v('100in500','v')+v('20in100','v')
        ref=v('500')
        for name,g in [('500',ref),('250',ref+v('250in500')),('100',ref+v('100in500')),
                       ('20',ref+v('100in500')+v('20in100')),('250-500',v('250in500')),
                       ('100-250',v('100in500')-v('250in500')),('20-100',v('20in100'))]:
            with np.errstate(invalid='ignore'):
                lo,hi=np.nanquantile((w@g)/(w@den),[.025,.975])
            rows.append([panel,name,g.sum()/den.sum(),lo,hi,int((g>0).sum()),int((den>0).sum())])
    return pd.DataFrame(rows,columns='panel scale gain lo hi positive blocks'.split())

def main():
    from pyproj import Transformer
    D={};loc=[];coverage=[];count=0
    for file in sorted(Path('out').glob('*.csv.gz')):
        tile=file.name[:5]
        with np.load(f'inputs/{tile}_p.npz') as p,np.load(f'inputs/{tile}_t.npz') as t:
            x,y=p['x'],p['y'];count+=len(x)
            proj=Transformer.from_crs(32600+int(tile[:2]),6933,always_xy=True)
            ex,ny=proj.transform(x.mean()+500,y.mean()-500)
            loc.append((tile,ex/1000,ny/1000))
            D[tile]={}
            for k,n,m,j in features(p,t):
                D[tile][k]=n,m
                if k.endswith('_500'): coverage.append((tile,k.split('_')[0],n,j))
            print(tile,count,flush=True)
    assert count==22032 and len(D)==95
    r,f=summary(D,pd.DataFrame(loc,columns=['tile','x','y']).set_index('tile'))
    replay=r[r.model=='replay'].iloc[0]
    assert replay.groups==524327 and abs(replay.r-.03091773178)<1e-6
    a=common(f)
    cov=pd.DataFrame(coverage,columns=['tile','panel','km','squares'])
    q=Path('forest');q.mkdir(exist_ok=True)
    for key,tab in [('summary',r),('blocks',f),('common',a),('coverage',cov)]:
        tab.to_csv(q/(key+'.csv'),index=False)
    (q/'README.md').write_text(Path('docs/S2_FOREST.md').read_text()+'\n\n'+cov.groupby('panel')[['km','squares']].sum().to_markdown()+'\n\n'+r.round(7).to_markdown(index=False)+'\n\n'+a.round(7).to_markdown(index=False)+'\n')
if __name__=='__main__': main()
