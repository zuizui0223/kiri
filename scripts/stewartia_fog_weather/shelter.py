from terrain_wind import tile,F,R,json,np,pickle
from learn import load

def profile(s):
    x,y=R[s][:2]
    az=np.deg2rad(np.arange(360))[:,None]
    r=np.arange(.3,6.01,.1)
    a=x+r*np.sin(az)/(111.32*np.cos(np.deg2rad(y)))
    b=y+r*np.cos(az)/111.32
    z=np.full(a.shape,np.nan)
    for i in np.unique(a.astype(int)):
        for j in np.unique(b.astype(int)):
            m=(a.astype(int)==i)&(b.astype(int)==j)
            if not m.any():continue
            h=tile(i,j)
            if h is None:continue
            z[m]=h[np.clip(((j+1-b[m])*1200).astype(int),0,1199),np.clip(((a[m]-i)*1200).astype(int),0,1199)]
    assert np.isfinite(z).all(),s
    z=np.roll(z,5,axis=0).reshape(36,10,-1).mean(1)
    base=F[s][0,0]
    angles=np.arctan((z-base)/(r*1000))
    sky=angles.max(1).clip(0)
    return sky,z[:,r>=3].mean(1),[sky.mean(),sky.std(),(sky<.025).mean(),np.mean(np.cos(sky)**2),np.mean((base-z[:,r>=3]).clip(0))]
def build():
    S=sorted(load('terrain_wind'))
    terrain={s:profile(s) for s in S}
    out={s:[] for s in S}
    for y in [2012,2016]:
        dirs=json.load(open(f'direction{y}.json'))
        others=json.load(open(f'other_wind{y}.json'))
        for s in S:
            sky,up,static=terrain[s]
            if s in dirs:
                a=json.load(open(f'era_{s}_{y}.json'))['hourly']
                a.update(dirs[s]['hourly'])
            else:a=others[s]['hourly']
            t,d,w,c,theta=[np.array(a[k],float) for k in ['temperature_2m','dew_point_2m','wind_speed_10m','cloud_cover_low','wind_direction_10m']]
            j=((theta+5)//10).astype(int)%36
            w/=3.6;c/=100
            lcl=125*(t-d).clip(0)
            exposed=np.exp(-sky[j]/.1)
            # Local dewpoint is a proxy for the approaching air mass.
            dz=(F[s][0,0]-up[j]).clip(0)
            reach=c/(1+np.exp((lcl-dz)/80))
            dt=np.array(a['time'],dtype='datetime64[h]')+np.timedelta64(9,'h')
            b=dt.astype('datetime64[M]').astype(int)%12+12*((dt.astype(int)%24<6)|(dt.astype(int)%24>=18))
            v=np.column_stack([c,c*(lcl<125),c*(lcl<250),reach,reach*w*exposed,exposed,(lcl<125)*(w<2)])
            out[s].append(np.array([np.r_[static,v[b==i].mean(0)] for i in range(24)]))
    return {s:np.mean(v,axis=0) for s,v in out.items()}
if __name__=='__main__':
    a=build()
    assert len(a)==57 and np.isfinite(list(a.values())).all()
    pickle.dump(a,open('shelter.pkl','wb'))
