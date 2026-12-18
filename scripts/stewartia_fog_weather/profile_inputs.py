from profile_fetch import *
import csv
def columns(t,l):
    key=int((t-dt.datetime(1900,1,1)).total_seconds()/3600)
    return [folder/(v+f'{key}.{l}.0.0.npz') for v in ['fraction_of_cloud_cover','geopotential']]
def sample(t,levels=(6,7)):
    pairs=[columns(t,l) for l in levels]
    c,g=[np.concatenate([np.load(p)['x'] for p in paths])[::-1] for paths in zip(*pairs)]
    g=g/9.80665
    assert np.all(np.diff(g,axis=0)>0) and c.min()>=-.001 and c.max()<=1.001
    out=[]
    for s in S:
        x,y,z=R[s]
        i,j=(90-y)*4-198,x*4-515
        weights=[]
        for a in [int(i),int(i)+1]:
            for b in [int(j),int(j)+1]:
                w=(1-abs(i-a))*(1-abs(j-b))
                h=g[:,a,b];v=c[:,a,b]
                u=np.array([0.,100.,300.,600.])
                # Absolute heights use lowest-level substitution below model terrain.
                targets=np.r_[z+u,h[0]+u]
                vals=np.interp(targets,h,v)
                weights.append(w*np.r_[vals,h[0],z<h[0],z>h[-1],z+600>h[-1]])
        out.append(np.sum(weights,axis=0))
    return np.array(out)
def build():
    U=np.array([sample(t) for t in times])
    assert U.shape==(96,57,12)
    V=U.reshape(4,12,2,57,12).mean(0).transpose(2,1,0,3).reshape(57,24,12)
    assert V[:,:,10].max()==0
    np.save('profile.npy',V)
    with open('profile_height.csv','w') as f:
        w=csv.writer(f);w.writerow('station height_m lowest_m below_share above_share above600_share at_height lowest'.split())
        for s,row in zip(S,V.mean(1)):
            w.writerow([s,R[s][2],*np.round(row[[8,9,10,11,0,4]],6)])
    with open('profile_sources.csv','w') as f:
        w=csv.writer(f);w.writerow(['utc','chunk','sha256'])
        for t in times:
            for l in (6,7):
                for p in columns(t,l):w.writerow([t,p.stem,str(np.load(p)['sha'])])
if __name__=='__main__':build()
