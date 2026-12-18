from seq_weather import *
def cold(a,g,mode):
 t,d,w,low,cloud,sw,ts,soil,p=a.T
 h=(np.arange(len(a))+9)%24
 night=((h>=19)|(h<=5))&(sw<10)
 drop=np.r_[np.zeros(3),t[:-3]-t[3:]].clip(0,6)
 source=night*(1-cloud/100)*(1+drop/3+(t-ts).clip(0,5)/3)
 depth=g[0]
 adv=np.zeros_like(source)
 if mode!='local':
    for lag,weight in enumerate(g[1:],1):
        adv[lag:]+=weight*source[:-lag]
 else:depth=0
 mix=np.exp(-.12*w**2) if mode!='still' else np.ones_like(w)
 decay=mix*np.exp(-1/(2+np.log1p(depth))-.003*sw)
 stock=np.zeros_like(w)
 for j in range(1,len(w)):
    stock[j]=decay[j]*stock[j-1]+mix[j]*(source[j]+adv[j])
 return np.column_stack([source,np.log1p(adv),np.log1p(stock)])
if __name__=='__main__':
 g=np.load('drainage.npy')
 for mode in ['routed','local','still']:
    out=np.zeros((9,57,2328,3),'f')
    for i,y in enumerate(years):
        for k,s in enumerate(S):
            if k in [22,23,24]:continue
            a=np.load(f'seq{y}_{k//8*8}.npz')[s]
            out[i,k]=cold(a,g[k],mode)
            a[1000:]=0
            np.testing.assert_array_equal(out[i,k,988:1000],cold(a,g[k],mode)[988:1000].astype('f'))
    assert np.isfinite(out).all()
    np.save(mode,out.reshape(-1,3))
