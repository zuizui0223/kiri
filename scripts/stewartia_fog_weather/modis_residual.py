from modis_fetch import jobs,path,Image
import numpy as np,csv,pickle,hashlib,xml.etree.ElementTree as ET
from terrain_project import center,geom
from sklearn.model_selection import GroupKFold
from sklearn.ensemble import ExtraTreesRegressor
from pyproj import Transformer
from scipy.stats import spearmanr
def load(n):return pickle.load(open(n+'.pkl','rb'))
def decode(keys,north=False):
    if north:from modis_north import path as source
    else:source=path
    lookup=np.full(256**3,-1,dtype=np.int16)
    for e in ET.parse('cth.xml').findall('.//ColorMapEntry'):
        if e.get('transparent')=='true':continue
        r,g,b=map(int,e.get('rgb').split(','))
        lookup[r*65536+g*256+b]=int(e.get('value')[1:].split(',')[0])+25
    assert (lookup>0).sum()==241
    x,y=np.array([center(k) for k in keys]).T
    i=np.floor(((45 if north else 41)-y)*50).astype(int);j=np.floor((x-(141 if north else 128))*50).astype(int)
    assert i.min()>=0 and j.min()>=0 and i.max()<600 and j.max()<750
    out=[]
    with open('north_manifest.csv' if north else 'modis_manifest.csv','w') as f:
        w=csv.writer(f);w.writerow('sensor phase date sha256 visible_pixels decoded_pixels sample_valid'.split())
        for job in jobs:
            file=source(job)
            a=np.array(Image.open(file),dtype=np.int32)
            h=lookup[(a[:,:,0]*256+a[:,:,1])*256+a[:,:,2]]
            v=a[:,:,3]==255
            h[~v]=-1
            assert not np.any(v&(h<0))
            sample=h[i,j];out.append(sample)
            w.writerow([*job,hashlib.sha256(file.read_bytes()).hexdigest(),v.sum(),(h>0).sum(),(sample>0).sum()])
    return np.stack(out,axis=1)
def main():
    P=load('eu_projection');G=load('projection_dem');env=load('MCI')
    keys=sorted(P)
    for k in set(P)-set(G):G[k]=geom(*center(k))
    south=[k for k in keys if center(k)[1]<41]
    north=[k for k in keys if center(k)[1]>=41]
    keys=south+north
    h=np.vstack([decode(south),decode(north,True)])
    z=np.array([G[k][0] for k in keys])
    agl=h-z[:,None]
    valid=h>0
    day=np.array([job[1]=='Day' for job in jobs])
    terra=np.array([job[0]=='Terra' for job in jobs])
    # All indices are fractions conditional on a decoded cloud-top retrieval.
    def fraction(v,limit):
        mask=valid&v
        return ((agl>=0)&(agl<limit)&mask).sum(1)/mask.sum(1)
    y=np.column_stack([fraction(True,2000),fraction(True,1000),fraction(True,3000),fraction(day,2000),fraction(~day,2000),fraction(terra,2000),fraction(~terra,2000),valid.mean(1)])
    assert np.isfinite(y).all()
    X=[]
    for k in keys:
        base,far,sky=G[k]
        X.append([base,P[k][1],base-far.mean(),far.std(),far.min(),far.max(),sky.mean(),sky.std(),(sky<.025).mean(),np.mean(np.cos(sky)**2),*far.reshape(4,9).mean(1),*sky.reshape(4,9).mean(1)])
    X=np.array(X)
    x0,y0=np.array([center(k[:6]+'55') for k in keys]).T
    xy=np.array(Transformer.from_crs(4326,6933,always_xy=True).transform(x0,y0)).T
    groups=np.unique(np.floor(xy/100000),axis=0,return_inverse=True)[1].ravel()
    use=np.array([k in env for k in keys])
    pred=np.empty_like(y)
    for tr,te in GroupKFold(5).split(X,y,groups):
        tr=tr[use[tr]]
        assert not set(groups[tr])&set(groups[te])
        m=ExtraTreesRegressor(n_estimators=90,min_samples_leaf=60,random_state=938,n_jobs=4,max_features=.8).fit(X[tr],y[tr])
        pred[te]=m.predict(X[te])
    residual=y-pred
    print('counts',len(keys),use.sum(),np.percentile(valid[use].sum(1),[0,5,50,95,100]))
    print('split raw/residual',*[spearmanr(a[use,5],a[use,6]).statistic for a in [y,residual]])
    print('rho height raw/residual',*[spearmanr(z[use],a[use,0]).statistic for a in [y,residual]])
    print('rho relief raw/residual',*[spearmanr(X[use,1],a[use,0]).statistic for a in [y,residual]])
    print('sigma',residual[use].std(0))
    pickle.dump(dict(zip(keys,np.c_[y,residual])),open('satellite.pkl','wb'))
if __name__=='__main__':main()
