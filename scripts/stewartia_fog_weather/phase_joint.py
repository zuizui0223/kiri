from layer_dense import *
from scipy.stats import spearmanr
from phase_obs import station
tp='https://storage.googleapis.com/gcp-public-data-arco-era5/ar/full_37-1h-0p25deg-chunk-1.zarr-v3/total_precipitation'
def fetch(t):
 k=int((t-dt.datetime(1900,1,1)).total_seconds()/3600)
 p=D/f'tp{k}.npy'
 if not p.exists():
    buf=subprocess.check_output(['curl','-fsSL','--max-time','80','--retry','2',f'{tp}/{k}.0.0'])
    a=np.frombuffer(blosc.decompress(buf),'<f4').reshape(721,1440)
    ix=np.array([[(int((90-y)*4)+i,int(x*4)+j) for i in (0,1) for j in (0,1)] for x,y,z,_ in sites.values()])
    val=1000*a[ix[:,:,0],ix[:,:,1]]
    assert np.isfinite(val).all()
    np.save(p,val)
 return np.load(p)[:len(S)]
def make():
 with concurrent.futures.ThreadPoolExecutor(8) as pool:
    precip=list(pool.map(fetch,dates))
 x,y,z=np.array([sites[s][:3] for s in S]).T
 fy,fx=((90-y)*4)%1,(x*4)%1
 w=np.stack([(1-fy)*(1-fx),(1-fy)*fx,fy*(1-fx),fy*fx],1)
 T=[]
 for t,p in zip(dates,precip):
    h=getcol(t.replace(hour=0),'geopotential')[:57]/9.80665
    c=getcol(t,'fraction_of_cloud_cover')[:57]
    grid=np.array([[np.interp(u+np.arange(0,601,50),g,v) for g,v in zip(H,C)] for u,H,C in zip(z,h,c)])
    low=grid[:,:,0]
    high=grid[:,:,1:].max(2)
    wet=p>=.1
    T.append(np.array([(q*w).sum(1) for q in [low,low*~wet,low*wet,np.maximum(high-low,0),((low<.05)&(high>=.5)),wet]]))
 V=np.mean(T,0).T
 assert np.allclose(V[:,0],V[:,1]+V[:,2])
 with open('phase_joint.csv','w') as f:
    a=csv.writer(f);a.writerow('station surface dry_contact wet_contact excess elevated_flag wet_share'.split())
    for s,v in zip(S,V):a.writerow([s,*v])
if __name__=='__main__':make()
