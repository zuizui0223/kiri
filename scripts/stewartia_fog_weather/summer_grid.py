from layer_gbif import *
import rasterio,pickle,hashlib
def inputs():
 e=pickle.load(open('phase_env.pkl','rb'))
 xy=sorted(set(coord(r) for k in taxa.values() for r in records(k) if coord(r)))
 H={}
 for name in sorted(set(tile(*k) for k in xy)):
    pts=[k for k in xy if tile(*k)==name]
    with rasterio.open('Copernicus_DSM_COG_30_'+name+'_00_DEM.tif') as ds:
        for p,v in zip(pts,ds.sample(pts)):H[p]=float(max(0,v[0]))
 return np.array([v[:3] for v in e.values()]+[R[s][:3] for s in S]+[(*p,H[p]) for p in xy])
def build():
 x,y,z=inputs().T
 i,j=(90+y)*4,x*4
 ids=[];weights=[]
 for a in (np.floor(i),np.floor(i)+1):
    for b in (np.floor(j),np.floor(j)+1):
        ids.append((a*1440+b).astype(int));weights.append((1-abs(a-i))*(1-abs(b-j)))
 ids=np.array(ids).T;w=np.array(weights).T
 total=0
 for m,days in [(6,30),(7,31),(8,31)]:
    f=Path(f'month_{m:02}.npz')
    assert hashlib.sha256(f.read_bytes()).hexdigest()==json.load(open(f'verified_{m:02}.json'))['sha256']
    with np.load(f) as d:
        ix=np.searchsorted(d['ids'],ids)
        assert (d['ids'][ix]==ids).all()
        lo=d['lo'];hi=d['hi'];offsets=np.cumsum(hi-lo+1)-(hi-lo+1)
        h=(z[:,None,None]+100+np.arange(0,601,50))/50
        valid=((h>=lo[ix,None])&(h<=hi[ix,None])|(w[:,:,None]<1e-10)).all(1)
        t=np.clip(h,lo[ix,None],hi[ix,None]);q=t.astype(int)
        j0=offsets[ix,None]+q-lo[ix,None];j1=np.minimum(j0+1,(offsets+hi-lo)[ix,None])
        n=d['n_all'][:,ix].sum(0)
        assert (n==960).all()
        def interp(k):
            v=d[k]
            a=(((1-t+q)*v[:,j0]+(t-q)*v[:,j1])/n[:,:,None]*w[None,:,:,None]).sum(2)
            a[:,~valid]=np.nan
            return a
        a=interp('s_all');b=interp('s_dry')
        dry=(d['n_dry'][:,ix]/n*w).sum(2)
        total+=days/92*np.stack([a,b,np.broadcast_to(dry[:,:,None],a.shape)])
        print(m,valid.sum(0),flush=True)
 a,b,p=total
 def band(h):return (h[:,0]/2+h[:,1:-1].sum(1)+h[:,-1]/2)/12
 fields=dict(dry_share=p.sum(0)[:,0],summer=a.sum(0)[:,0],dry=b.sum(0)[:,0]/p.sum(0)[:,0],dry_day=b[0,:,0]/p[0,:,0],dry_night=b[1,:,0]/p[1,:,0],dry_joint=b.sum(0)[:,0],dry_band=band(b.sum(0)/p.sum(0)),wet_band=band((a-b).sum(0)/(1-p.sum(0))))
 np.savez('summer_grid.npz',**fields)
if __name__=='__main__':build()
