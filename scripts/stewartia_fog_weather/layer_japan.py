from layer_dense import *
def run():
 x,y,z=np.array([sites[s][:3] for s in S]).T
 fy,fx=((90-y)*4)%1,(x*4)%1
 w=np.stack([(1-fy)*(1-fx),(1-fy)*fx,fy*(1-fx),fy*fx],1)
 P=np.zeros((57,24,3))
 for t in dates[:24]:
    h=getcol(t,'geopotential')[:57]/9.80665
    base=np.broadcast_to(z[:,None],h.shape[:2])
    for night,hh in enumerate([[21,0,3,6],[9,12,15,18]]):
        c=np.mean([getcol(t.replace(hour=j),'fraction_of_cloud_cover')[:57] for j in hh],0)
        month=t.month-1+12*night
        for j,anchor in enumerate([base,np.maximum(base,h[:,:,0]),h[:,:,0]]):
            heights=anchor[:,:,None]+np.arange(0,601,50)
            assert not np.any((heights>h[:,:,-1,None])&(w[:,:,None]>1e-10))
            m=np.array([[np.interp(u,g,v) for u,g,v in zip(row,H,C)] for row,H,C in zip(heights,h,c)])
            val=(m*w[:,:,None]).sum(1)
            P[:,month,j]+=(val[:,0]/2+val[:,1:-1].sum(1)+val[:,-1]/2)/24
 assert np.allclose(P.mean(1),np.trapezoid(np.load('layer_dense.npy').mean(0)[:,:57],axis=2).T/12,atol=1e-6)
 np.save('layer_japan.npy',P)
if __name__=='__main__':run()
