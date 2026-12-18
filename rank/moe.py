from local import data,augment,coord,features,extra,np,pd,haversine_distances,StandardScaler
from scipy.special import softmax,expit
def fit(X,y,T,gidx,seed,gate):
    rng=np.random.default_rng(seed)
    par=[rng.normal(size=(i,j))*np.sqrt(2/(i+j)) if i else np.zeros(j) for i,j in [(X.shape[1],24),(0,24),(24,12),(0,12),(12,3),(0,3),(len(gidx),3),(0,3)]]
    m=[0]*8;v=[0]*8
    def forward(A):
        h=np.tanh(A@par[0]+par[1])
        z=np.tanh(h@par[2]+par[3])
        heads=z@par[4]+par[5]
        w=softmax((A[:,gidx]@par[6]+par[7])*gate,axis=1)
        return h,z,heads,w,(heads*w).sum(1)
    i,j=np.where(y[:,None]>y[None,:])
    assert len(i)>0
    for step in range(1,101):
        h,z,heads,w,f=forward(X)
        t=expit(f[j]-f[i])/len(i)
        grad=(f-y)/len(y)+np.bincount(j,t,len(y))-np.bincount(i,t,len(y))
        c=grad[:,None]*w
        r=c*(heads-f[:,None])*gate
        b=(c@par[4].T)*(1-z*z)
        a=(b@par[2].T)*(1-h*h)
        for k,g in enumerate([X.T@a,a.sum(0),h.T@b,b.sum(0),z.T@c,c.sum(0),X[:,gidx].T@r,r.sum(0)]):
            g+=.001*par[k]
            m[k]=.9*m[k]+.1*g;v[k]=.999*v[k]+.001*g*g
            par[k]-=.005*m[k]/(1-.9**step)/(np.sqrt(v[k]/(1-.999**step))+1e-8)
    return forward(T)[-1]
def predict(tr,te,f,g):
    assert not set(tr.STATION)&set(te.STATION)
    med=tr[f].median()
    scale=StandardScaler().fit(tr[f].fillna(med))
    X,T=[scale.transform(u[f].fillna(med)).clip(-4,4) for u in (tr,te)]
    y=np.log(tr.obs.to_numpy()+.001)
    z=(y-y.mean())/y.std()
    return [np.mean([fit(X,z,T,[f.index(c) for c in g],s,gate) for s in range(8)],0) for gate in [0,1]]
if __name__=='__main__':
 panels=[data(src,k,augment) for src,k in [('regional',16618562655),('regionaltest',16620115927),('globaltest',16611130362)]]
 old=pd.concat([pd.read_csv(p,dtype={'STATION':str}) for p in ['local.csv','reverse.csv']])
 out=[]
 for a,b,name in [(0,1,'regionaltest'),(0,2,'globaltest'),(1,0,'reverse2024')]:
    train,test=panels[a],panels[b]
    dist=haversine_distances(coord(train),coord(test)).min(1)*6371
    pool=train[(dist>=100)&~train.STATION.isin(test.STATION)]
    for r in ['day','night']:
        tr=pool[pool.regime==r];te=test[test.regime==r]
        p=old[(old.panel==name)&(old.regime==r)].set_index('STATION').loc[te.STATION].copy()
        np.testing.assert_allclose(p.obs,te.obs)
        p['equal'],p['moe']=predict(tr,te,features+extra,['wind10_ms','surface_rh_water','stability_proxy_K','moist','near','far','era5_lowest_cloud_fraction'])
        print(name,r,len(p),flush=True)
        out.append(p.reset_index())
 df=pd.concat(out)
 assert len(df)==1149 and df.STATION.nunique()==589
 df.to_csv('moe.csv',index=False)
