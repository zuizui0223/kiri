from layer_fetch import *
def getcol(t,v):
    ar=[]
    for l in (6,7):
        with np.load(path(t,v,l)) as d:
            assert np.array_equal(d['ids'],list(sites))
            ar.append(d['x'])
    return np.concatenate(ar)[::-1].transpose(1,2,0)
def build():
    x,y,z=np.array([r[:3] for r in sites.values()]).T
    fy,fx=((90-y)*4)%1,(x*4)%1
    w=np.stack([(1-fy)*(1-fx),(1-fy)*fx,fy*(1-fx),fy*fx],1)
    assert np.allclose(w.sum(1),1)
    res=[]
    for t in dates[:24]:
        h=getcol(t,'geopotential')/9.80665
        assert np.all(np.diff(h,axis=-1)>0)
        c=np.mean([getcol(t.replace(hour=j),'fraction_of_cloud_cover') for j in range(0,24,3)],axis=0)
        assert c.min()>=-.001 and c.max()<=1.001
        base=np.broadcast_to(z[:,None],h.shape[:2])
        p=[]
        for anchor in [base,np.maximum(base,h[:,:,0]),h[:,:,0]]:
            heights=anchor[:,:,None]+np.arange(0,601,50)
            m=np.array([[np.interp(u,g,v) for u,g,v in zip(row,H,C)] for row,H,C in zip(heights,h,c)])
            bad=((heights>h[:,:,-1,None])&(w[:,:,None]>1e-10)).any(1)
            val=(m*w[:,:,None]).sum(1)
            val[bad]=np.nan
            p.append(val)
        res.append(p)
    np.save('layer_dense.npy',np.array(res).reshape(2,12,3,len(sites),13).mean(1))
if __name__=='__main__':build()
